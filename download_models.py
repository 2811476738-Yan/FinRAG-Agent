#!/usr/bin/env python3
"""
模型下载脚本 - 将Embedding模型和LLM模型下载到项目本地目录
模型会保存到 models/embedding/ 和 models/llm/ 目录
"""

import os
import sys
from pathlib import Path
import urllib.request
import zipfile
import shutil

PROJECT_ROOT = Path(__file__).parent.parent
EMBEDDING_MODEL_PATH = PROJECT_ROOT / "models" / "embedding"
LLM_MODEL_PATH = PROJECT_ROOT / "models" / "llm"

def download_file(url: str, dest_path: Path, show_progress=True):
    """下载文件到指定路径"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    def reporthook(block_num, block_size, total_size):
        if show_progress and total_size > 0:
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 // total_size)
            bar_len = 40
            filled = bar_len * percent // 100
            bar = '█' * filled + '░' * (bar_len - filled)
            sys.stdout.write(f'\r下载中: [{bar}] {percent}% ({downloaded/1024/1024:.1f}MB)')
            sys.stdout.flush()
            if block_num * block_size >= total_size:
                sys.stdout.write('\n')

    print(f"正在下载: {url}")
    print(f"保存到: {dest_path}")

    try:
        urllib.request.urlretrieve(url, dest_path, reporthook)
        print(f"下载完成: {dest_path}")
        return True
    except Exception as e:
        print(f"\n下载失败: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False

def download_embedding_model():
    """
    下载 all-MiniLM-L6-v2 Embedding模型
    该模型会被sentence-transformers库自动下载到缓存目录
    我们将其复制到项目本地目录
    """
    print("=" * 60)
    print("📥 步骤1: 下载 Embedding 模型 (all-MiniLM-L6-v2)")
    print("=" * 60)

    from sentence_transformers import SentenceTransformer

    print("正在下载模型到缓存目录...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    cache_path = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = cache_path / "models--sentence-transformers--all-MiniLM-L6-v2"

    print(f"模型缓存路径: {model_dir}")

    if model_dir.exists():
        local_path = EMBEDDING_MODEL_PATH / "all-MiniLM-L6-v2"
        local_path.mkdir(parents=True, exist_ok=True)

        print(f"正在复制模型到本地目录: {local_path}")
        if (local_path / "config.json").exists():
            print("模型已存在于本地目录，跳过复制")
            return True

        for item in model_dir.rglob("*"):
            if item.is_file():
                rel_path = item.relative_to(model_dir)
                dest_file = local_path / rel_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest_file)

        print(f"✅ Embedding模型已保存到: {local_path}")

        total_size = sum(f.stat().st_size for f in local_path.rglob("*") if f.is_file())
        print(f"模型大小: {total_size / 1024 / 1024:.2f} MB")
        return True
    else:
        print("❌ 模型缓存目录不存在")
        return False

def download_llm_model():
    """
    下载 TinyLlama-1.1B-Chat-v1.0 模型
    使用 GPT4All 库下载，这是一个开源的本地LLM库
    """
    print("\n" + "=" * 60)
    print("📥 步骤2: 下载 LLM 模型 (TinyLlama-1.1B)")
    print("=" * 60)

    try:
        import gpt4all
    except ImportError:
        print("正在安装 gpt4all 库...")
        os.system(f"{sys.executable} -m pip install gpt4all -q")
        import gpt4all

    LLM_MODEL_NAME = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    print(f"正在下载 TinyLlama 模型 ({LLM_MODEL_NAME})...")
    print(f"模型将保存到: {LLM_MODEL_PATH}")

    LLM_MODEL_PATH.mkdir(parents=True, exist_ok=True)

    try:
        print("开始下载模型 (约800MB)，请耐心等待...")
        model = gpt4all.GPT4All(model_name=LLM_MODEL_NAME,
                                model_path=str(LLM_MODEL_PATH),
                                allow_download=True)

        model_path = LLM_MODEL_PATH / LLM_MODEL_NAME
        if model_path.exists():
            size = model_path.stat().st_size
            print(f"\n✅ LLM模型已保存到: {model_path}")
            print(f"模型大小: {size / 1024 / 1024:.2f} MB")
            return True
        else:
            print("❌ 模型下载失败")
            return False

    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False

def main():
    print("\n" + "=" * 60)
    print("🚀 FinRAG Agent - 本地模型下载工具")
    print("=" * 60)
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"Embedding模型目录: {EMBEDDING_MODEL_PATH}")
    print(f"LLM模型目录: {LLM_MODEL_PATH}")
    print()

    os.makedirs(EMBEDDING_MODEL_PATH, exist_ok=True)
    os.makedirs(LLM_MODEL_PATH, exist_ok=True)

    success = True

    if not download_embedding_model():
        success = False

    if not download_llm_model():
        success = False

    print("\n" + "=" * 60)
    if success:
        print("✅ 所有模型下载完成！")
    else:
        print("⚠️ 部分模型下载失败，请检查网络连接后重试")
    print("=" * 60)

    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
