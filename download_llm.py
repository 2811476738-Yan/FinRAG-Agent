#!/usr/bin/env python3
"""
LLM模型下载脚本
下载TinyLlama GGUF模型到项目本地目录
"""

import os
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
LLM_PATH = PROJECT_ROOT / "models" / "llm"
LLM_PATH.mkdir(parents=True, exist_ok=True)

def download_llm_model():
    """下载LLM模型"""
    model_name = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
    local_path = LLM_PATH / model_name

    if local_path.exists():
        print(f"Model already exists: {local_path}")
        print(f"Size: {local_path.stat().st_size / 1024 / 1024 / 1024:.2f} GB")
        return True

    print("Downloading TinyLlama 1.1B GGUF model...")
    print(f"File: {model_name}")
    print(f"Destination: {local_path}")
    print("This may take several minutes for ~700MB download...")

    urls_to_try = [
        "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
        "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_S.gguf",
        "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf",
    ]

    downloaded = False
    for url in urls_to_try:
        try:
            print(f"\nTrying: {url.split('/')[-1]}")
            response = requests.get(url, stream=True, timeout=60, allow_redirects=True)
            if response.status_code == 200:
                total_size = int(response.headers.get('content-length', 0))
                print(f"File size: {total_size / 1024 / 1024:.2f} MB")

                downloaded_bytes = 0
                with open(local_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            downloaded_bytes += len(chunk)
                            if total_size > 0:
                                percent = (downloaded_bytes / total_size) * 100
                                if downloaded_bytes % (5 * 1024 * 1024) < 8192:
                                    print(f"\rProgress: {percent:.1f}% ({downloaded_bytes / 1024 / 1024:.1f} MB)", end='', flush=True)

                print(f"\n[OK] Downloaded successfully!")
                downloaded = True
                break
            else:
                print(f"  HTTP {response.status_code}")
        except Exception as e:
            print(f"  Error: {e}")

    if not downloaded:
        print("\n[ERROR] All download attempts failed")
        print("\nAlternative: Manual download")
        print("1. Visit: https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
        print("2. Download any Q4_0 or Q5_K_M GGUF file")
        print(f"3. Save to: {LLM_PATH}")
        print("4. Rename to: tinyllama-1.1b-chat-v1.0.Q4_0.gguf")
        return False

    if local_path.exists():
        print(f"\n[OK] LLM model saved to: {local_path}")
        print(f"Size: {local_path.stat().st_size / 1024 / 1024 / 1024:.2f} GB")
        return True

    return False

if __name__ == "__main__":
    print("=" * 60)
    print("LLM Model Downloader - TinyLlama 1.1B")
    print("=" * 60)

    if download_llm_model():
        print("\n[OK] Done!")
    else:
        print("\n[WARNING] Download incomplete")
