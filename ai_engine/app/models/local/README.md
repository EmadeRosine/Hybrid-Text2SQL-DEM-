# Local Qwen adapter

`QwenLocalModel` wraps the recovered `LocalCausalLLM` behaviour. The baseline defaults remain greedy/deterministic generation, 2048 input tokens and 220 new tokens. Model loading is lazy and happens once per instance. The module does not download a model during import or unit tests.

Example (from `ai_engine`):

```python
from app.models.local import QwenLocalModel

llm = QwenLocalModel()
print(llm.generate("Generate SQL for: list all students"))
```

For offline loading, use `QwenLocalModel(local_files_only=True, model_id=r'path\to\model')`. CPU is selected automatically when CUDA is unavailable. This wrapper does not enable quantization or change prompting/generation strategy; those remain separate experiments.
