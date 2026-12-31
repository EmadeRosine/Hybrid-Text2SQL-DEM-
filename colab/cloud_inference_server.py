"""
Google Colab Cloud Inference Server for Hybrid Text-to-SQL.

Run on Google Colab (Runtime -> Change runtime type -> T4 GPU):
    !pip install -q fastapi uvicorn transformers accelerate pyngrok pydantic

Then set your ngrok authtoken (optional if using cloudflared) and run:
    !python colab/cloud_inference_server.py
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("CLOUD_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
API_KEY = os.environ.get("CLOUD_API_KEY", "").strip() or None
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "220"))

app = FastAPI(title="Hybrid Text-to-SQL Cloud Inference Server")

tokenizer = None
model = None


class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=1)
    db_id: str = Field(..., min_length=1)
    schema_text: Optional[str] = Field(default=None, alias="schema")


def _extract_sql(text: str) -> str:
    if not text:
        return ""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def _load_model() -> None:
    global tokenizer, model
    if model is not None:
        return
    print(f"Loading cloud model: {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    print("Cloud model loaded successfully.")


@app.on_event("startup")
def startup_event() -> None:
    _load_model()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_name": MODEL_ID,
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/generate")
def generate(
    req: GenerateRequest,
    authorization: Optional[str] = Header(default=None),
) -> dict:
    if API_KEY:
        expected = f"Bearer {API_KEY}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    _load_model()
    schema_block = req.schema_text.strip() if req.schema_text else "(schema not provided)"
    prompt = (
        "You are an expert SQLite Text-to-SQL assistant.\n"
        "Return ONLY a single valid read-only SQLite SQL query inside ```sql ... ```.\n\n"
        f"Database: {req.db_id}\n"
        f"Schema:\n{schema_block}\n\n"
        f"Question: {req.question}\n"
        "SQL:"
    )

    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        text_input = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        text_input = prompt

    inputs = tokenizer(text_input, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
    latency = time.perf_counter() - start

    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    sql = _extract_sql(raw_output)

    return {
        "sql": sql,
        "model_name": MODEL_ID,
        "latency_seconds": round(latency, 4),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)