"""
Config package initialization
支持本地模型和云端模型的灵活切换
"""

import sys
from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""
    OPENAI_API_BASE: str = "https://api.openai.com/v1"

    USE_LOCAL_MODELS: bool = True

    LOCAL_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    LOCAL_LLM_MODEL: str = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    MODEL_CACHE_DIR: str = "./models"
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    DATA_DIR: str = "./data/documents"
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data"
DOCUMENTS_PATH = DATA_PATH / "documents"
INDEX_PATH = DATA_PATH / "faiss_index"
MODELS_PATH = PROJECT_ROOT / "models"
EMBEDDING_MODEL_PATH = MODELS_PATH / "embedding"
LLM_MODEL_PATH = MODELS_PATH / "llm"

from .local_config import (
    LOCAL_MODELS_CONFIG,
    VECTOR_DB_CONFIG,
    DOCUMENTS_CONFIG,
    RAG_CONFIG,
    LLM_GENERATION_CONFIG
)

__all__ = [
    "settings",
    "PROJECT_ROOT",
    "DATA_PATH",
    "DOCUMENTS_PATH",
    "INDEX_PATH",
    "MODELS_PATH",
    "EMBEDDING_MODEL_PATH",
    "LLM_MODEL_PATH",
    "LOCAL_MODELS_CONFIG",
    "VECTOR_DB_CONFIG",
    "DOCUMENTS_CONFIG",
    "RAG_CONFIG",
    "LLM_GENERATION_CONFIG"
]
