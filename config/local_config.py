"""
本地模型配置文件
定义所有本地模型的路径和参数
"""

from pathlib import Path
import os

BASE_DIR = Path(__file__).parent.parent

LOCAL_MODELS_CONFIG = {
    "embedding": {
        "model_name": "all-MiniLM-L6-v2",
        "model_path": BASE_DIR / "models" / "embedding" / "all-MiniLM-L6-v2",
        "dimension": 384,
        "description": "Sentence Transformer Embedding模型，用于将文本转换为向量"
    },

    "llm": {
        "model_name": "tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
        "model_path": BASE_DIR / "models" / "llm",
        "model_type": "gpt4all",
        "temperature": 0.1,
        "max_tokens": 2048,
        "context_length": 2048,
        "description": "TinyLlama 1.1B 本地大模型，用于生成回答"
    }
}

VECTOR_DB_CONFIG = {
    "index_path": BASE_DIR / "data" / "faiss_index",
    "index_name": "financial_docs.index",
    "doc_store_path": BASE_DIR / "data" / "faiss_index" / "doc_store.pkl"
}

DOCUMENTS_CONFIG = {
    "documents_path": BASE_DIR / "data" / "documents",
    "supported_formats": [".pdf", ".txt", ".csv", ".json", ".html"],
    "chunk_size": 1000,
    "chunk_overlap": 200
}

RAG_CONFIG = {
    "top_k": 5,
    "similarity_threshold": 0.7,
    "hybrid_search": True
}

LLM_GENERATION_CONFIG = {
    "system_prompt": """你是一名专业的金融投资分析师。请根据提供的上下文信息，用中文回答用户的问题。
如果上下文中没有相关信息，请明确指出，并尝试基于你的金融知识提供一般性建议。
请给出具体的数据支持和分析逻辑。""",
    "use_history": True,
    "max_conversation_turns": 10
}
