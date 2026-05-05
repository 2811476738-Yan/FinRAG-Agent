#!/usr/bin/env python3
"""
模型下载脚本
将所有模型下载并保存到项目本地目录
"""

import os
os.environ['HF_HUB_ENABLE_SYMLINKS'] = '0'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
MODELS_PATH = PROJECT_ROOT / "models"
EMBEDDING_PATH = MODELS_PATH / "embedding"
LLM_PATH = MODELS_PATH / "llm"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

def create_dirs():
    """创建模型目录"""
    EMBEDDING_PATH.mkdir(parents=True, exist_ok=True)
    LLM_PATH.mkdir(parents=True, exist_ok=True)
    print("模型目录已创建:")
    print(f"  - Embedding: {EMBEDDING_PATH}")
    print(f"  - LLM: {LLM_PATH}")

def download_embedding_model():
    """下载并保存Embedding模型到本地"""
    print("\n" + "=" * 60)
    print(f"[STEP 1] Downloading Embedding Model ({EMBEDDING_MODEL_NAME})")
    print("=" * 60)

    local_model_path = EMBEDDING_PATH / EMBEDDING_MODEL_NAME

    if (local_model_path / "config.json").exists():
        print(f"Model already exists: {local_model_path}")
        total_size = sum(f.stat().st_size for f in local_model_path.rglob("*") if f.is_file())
        print(f"Model size: {total_size / 1024 / 1024:.2f} MB")
        return True

    print(f"\nDownloading model to cache directory...")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    cache_path = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = None

    for item in cache_path.iterdir():
        if "sentence-transformers" in item.name.lower() and "all-MiniLM" in item.name:
            model_dir = item
            break

    if model_dir is None:
        for item in cache_path.iterdir():
            if "all-MiniLM" in item.name:
                model_dir = item
                break

    if model_dir and model_dir.exists():
        print(f"Found cache: {model_dir}")
        print(f"Copying model to: {local_model_path}")

        if local_model_path.exists():
            shutil.rmtree(local_model_path)
        local_model_path.mkdir(parents=True, exist_ok=True)

        for item in model_dir.rglob("*"):
            if item.is_file():
                rel_path = item.relative_to(model_dir)
                dest_file = local_model_path / rel_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(item, dest_file)
                except Exception as e:
                    print(f"Copy failed {item}: {e}")

        print(f"[OK] Embedding model saved to: {local_model_path}")
        total_size = sum(f.stat().st_size for f in local_model_path.rglob("*") if f.is_file())
        print(f"Model size: {total_size / 1024 / 1024:.2f} MB")
        return True
    else:
        print("[ERROR] Model cache not found")
        return False

def download_llm_model():
    """下载并保存LLM模型到本地"""
    print("\n" + "=" * 60)
    print(f"[STEP 2] Downloading LLM Model ({LLM_MODEL_NAME})")
    print("=" * 60)

    local_model_path = LLM_PATH / LLM_MODEL_NAME

    if local_model_path.exists():
        print(f"Model already exists: {local_model_path}")
        size = local_model_path.stat().st_size
        print(f"Model size: {size / 1024 / 1024 / 1024:.2f} GB")
        return True

    print(f"\nDownloading TinyLlama 1.1B model...")
    print("Note: This is a ~1GB model file, download may take a few minutes")

    try:
        from gpt4all import GPT4All
        print("GPT4All library ready")

        print(f"\nDownloading model to: {local_model_path}")
        model = GPT4All(model_name=LLM_MODEL_NAME, model_path=str(LLM_PATH), verbose=False)

        if local_model_path.exists():
            print(f"[OK] LLM model saved to: {local_model_path}")
            size = local_model_path.stat().st_size
            print(f"Model size: {size / 1024 / 1024 / 1024:.2f} GB")
            return True
        else:
            print("[ERROR] Model download failed")
            return False

    except ImportError:
        print("gpt4all not installed, trying direct download...")

        url = f"https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/{LLM_MODEL_NAME}"

        try:
            import requests
            print(f"Downloading from HuggingFace: {url}")

            response = requests.get(url, stream=True, timeout=300)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            print(f"File size: {total_size / 1024 / 1024 / 1024:.2f} GB")

            downloaded = 0
            with open(local_model_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0 and downloaded % (10 * 1024 * 1024) < 8192:
                            percent = (downloaded / total_size) * 100
                            print(f"\rDownload progress: {percent:.1f}%", end='', flush=True)

            print(f"\n[OK] LLM model saved to: {local_model_path}")
            size = local_model_path.stat().st_size
            print(f"Model size: {size / 1024 / 1024 / 1024:.2f} GB")
            return True

        except Exception as e:
            print(f"[ERROR] Download failed: {e}")
            print("\nManual download instructions:")
            print(f"1. Visit: https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
            print(f"2. Download file: {LLM_MODEL_NAME}")
            print(f"3. Save to: {LLM_PATH}")
            return False

def main():
    print("=" * 60)
    print("FinRAG Agent - Local Model Downloader")
    print("=" * 60)

    create_dirs()

    success_count = 0
    total_count = 2

    if download_embedding_model():
        success_count += 1

    if download_llm_model():
        success_count += 1

    print("\n" + "=" * 60)
    print("[STAT] Download Summary")
    print("=" * 60)
    print(f"Success: {success_count}/{total_count}")

    embedding_size = 0
    if EMBEDDING_PATH.exists():
        embedding_size = sum(f.stat().st_size for f in EMBEDDING_PATH.rglob("*") if f.is_file())

    llm_size = 0
    llm_file = LLM_PATH / LLM_MODEL_NAME
    if llm_file.exists():
        llm_size = llm_file.stat().st_size

    total_size = embedding_size + llm_size
    print(f"\nTotal model size: {total_size / 1024 / 1024:.2f} MB")
    print(f"  - Embedding: {embedding_size / 1024 / 1024:.2f} MB")
    print(f"  - LLM: {llm_size / 1024 / 1024 / 1024:.2f} GB")

    print("\n" + "=" * 60)
    if success_count == total_count:
        print("[OK] All models downloaded successfully!")
    else:
        print("[WARNING] Some models failed to download")
    print("=" * 60)

if __name__ == "__main__":
    main()
