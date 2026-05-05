#!/usr/bin/env python3
import os
import shutil
import shutil

os.environ['HF_HUB_ENABLE_SYMLINKS'] = '0'

cache_path = os.path.expanduser("~/.cache/huggingface/hub")
if os.path.exists(cache_path):
    for item in os.listdir(cache_path):
        if 'all-MiniLM' in item:
            full_path = os.path.join(cache_path, item)
            print(f"Removing corrupted cache: {full_path}")
            shutil.rmtree(full_path, ignore_errors=True)

print("Cache cleared. Now downloading model...")
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('all-MiniLM-L6-v2')
print(f"Model loaded successfully!")
print(f"Model dimension: {m.get_sentence_embedding_dimension()}")
