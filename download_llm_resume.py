#!/usr/bin/env python3
"""
LLM模型下载脚本 - 支持断点续传
"""

import os
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
LLM_PATH = PROJECT_ROOT / "models" / "llm"
LLM_PATH.mkdir(parents=True, exist_ok=True)

def download_llm_model():
    """下载LLM模型 - 支持断点续传"""
    model_name = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
    local_path = LLM_PATH / model_name

    url = "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    current_size = 0
    if local_path.exists():
        current_size = local_path.stat().st_size
        print(f"Found existing file: {current_size / 1024 / 1024:.2f} MB")

    print(f"\nDownloading TinyLlama 1.1B GGUF model...")
    print(f"Destination: {local_path}")

    try:
        headers = {}
        if current_size > 0:
            headers['Range'] = f'bytes={current_size}-'
            print(f"Resuming from: {current_size / 1024 / 1024:.2f} MB")

        response = requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True)

        if response.status_code not in (200, 206):
            print(f"HTTP {response.status_code}")
            if current_size > 0:
                print("Server doesn't support resume, deleting partial file...")
                local_path.unlink()
                current_size = 0
                response = requests.get(url, stream=True, timeout=60, allow_redirects=True)

        total_size = int(response.headers.get('content-length', 0)) + current_size
        print(f"Total size: {total_size / 1024 / 1024:.2f} MB")

        mode = 'ab' if current_size > 0 else 'wb'
        downloaded_bytes = current_size

        with open(local_path, mode) as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded_bytes += len(chunk)
                    if total_size > 0:
                        percent = (downloaded_bytes / total_size) * 100
                        if downloaded_bytes % (5 * 1024 * 1024) < 8192:
                            print(f"\rProgress: {percent:.1f}% ({downloaded_bytes / 1024 / 1024:.1f} MB)", end='', flush=True)

        print(f"\n[OK] Downloaded successfully!")
        print(f"Final size: {local_path.stat().st_size / 1024 / 1024:.2f} MB")
        return True

    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        if local_path.exists():
            print(f"Partial file saved: {local_path.stat().st_size / 1024 / 1024:.2f} MB")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("LLM Model Downloader (with resume support)")
    print("=" * 60)
    download_llm_model()
