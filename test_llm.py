#!/usr/bin/env python3
"""测试本地LLM是否能正常生成回答"""

import os
os.environ['HF_HUB_ENABLE_SYMLINKS'] = '0'

from pathlib import Path

LLM_MODEL_PATH = Path(__file__).parent / "models" / "llm"
model_name = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
model_path = LLM_MODEL_PATH / model_name

print(f"Model path: {model_path}")
print(f"Exists: {model_path.exists()}")
print(f"Size: {model_path.stat().st_size / 1024 / 1024:.2f} MB")

print("\nLoading GPT4All...")
from gpt4all import GPT4All

print("\nLoading model...")
try:
    model = GPT4All(
        model_name=model_name,
        model_path=str(LLM_MODEL_PATH),
        allow_download=False,
        verbose=False,
    )
    print("Model loaded!")

    print("\nGenerating response...")
    prompt = "用户: 你好，请介绍一下你自己\n\n助手:"
    response = model.generate(prompt, max_tokens=100, temp=0.1)
    print(f"Response: {response}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
