"""Local Qwen causal-LM adapter.

The loading and deterministic generation defaults mirror LocalCausalLLM in the
recovered research script. Heavy dependencies are imported only when load() is
called, so the module and its tests can be used without downloading a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Optional


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(frozen=True)
class QwenGenerationConfig:
    max_new_tokens: int = 220
    max_input_tokens: int = 2048
    do_sample: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.max_input_tokens < 1:
            raise ValueError("max_input_tokens must be positive")
        if self.do_sample:
            raise ValueError("Baseline generation is deterministic; do_sample must be False")


class QwenLocalModel:
    """Reusable local Qwen model wrapper with lazy, one-time loading."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: Optional[str] = None,
                 local_files_only: bool = False, trust_remote_code: bool = False,
                 torch_module: Any = None, tokenizer: Any = None, model: Any = None):
        self.model_id = model_id
        self.requested_device = device
        self.device: Optional[str] = None
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self._torch = torch_module
        self.tokenizer = tokenizer
        self.model = model
        self.load_seconds: Optional[float] = None
        self.loaded = tokenizer is not None and model is not None
        if self.loaded:
            self.device = device or "cpu"

    def load(self) -> "QwenLocalModel":
        if self.loaded:
            return self
        started = perf_counter()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Qwen dependencies are unavailable. Install the project's pinned "
                "PyTorch and Transformers dependencies in the active virtual environment."
            ) from exc
        self._torch = torch
        self.device = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")
        source = str(self.model_id)
        common = {"local_files_only": self.local_files_only,
                  "trust_remote_code": self.trust_remote_code}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(source, **common)
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                source, torch_dtype=dtype, low_cpu_mem_usage=True, **common
            )
            self.model.to(self.device)
            self.model.eval()
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception:
            self.tokenizer = None
            self.model = None
            self.loaded = False
            raise
        self.load_seconds = perf_counter() - started
        self.loaded = True
        return self

    def generate(self, prompt: str, config: Optional[QwenGenerationConfig] = None,
                 max_new_tokens: Optional[int] = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not self.loaded:
            self.load()
        cfg = config or QwenGenerationConfig()
        if max_new_tokens is not None:
            cfg = QwenGenerationConfig(max_new_tokens=max_new_tokens,
                                       max_input_tokens=cfg.max_input_tokens)
        rendered = prompt
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True
                )
            except Exception:
                rendered = prompt
        inputs = self.tokenizer(rendered, return_tensors="pt", truncation=True,
                                max_length=cfg.max_input_tokens).to(self.device)
        input_length = inputs["input_ids"].shape[1]
        started = perf_counter()
        with self._torch.inference_mode():
            outputs = self.model.generate(
                **inputs, max_new_tokens=cfg.max_new_tokens,
                do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        elapsed = perf_counter() - started
        generated = outputs[0][input_length:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        self.last_inference_seconds = elapsed
        return text

    def generate_with_metadata(self, prompt: str,
                               config: Optional[QwenGenerationConfig] = None) -> dict:
        output = self.generate(prompt, config=config)
        return {"text": output, "model_id": self.model_id,
                "device": self.device,
                "inference_seconds": getattr(self, "last_inference_seconds", None),
                "load_seconds": self.load_seconds}

    def unload(self) -> None:
        """Release model references; CUDA cache cleanup is best-effort."""
        self.model = None
        self.tokenizer = None
        self.loaded = False
        if self._torch is not None and getattr(self._torch, "cuda", None) is not None:
            try:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
            except Exception:
                pass
