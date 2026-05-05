"""
本地向量存储模块
使用本地Sentence Transformer Embedding模型
"""

import faiss
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
from src.utils.logger import get_logger
from config import EMBEDDING_MODEL_PATH

logger = get_logger(__name__)

class VectorStore:
    """
    本地向量存储类
    使用本地Embedding模型生成向量，存储到本地FAISS索引
    """

    def __init__(self, index_path: str, model_name: str = 'all-MiniLM-L6-v2'):
        self.index_path = Path(index_path)
        self.model_name = model_name
        self.embedding_dimension = 384

        self._init_embedding_model()
        self._load_or_create_index()

    def _init_embedding_model(self):
        """
        初始化Embedding模型
        直接使用模型名称，自动从HuggingFace下载或使用缓存
        """
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Embedding model loaded successfully: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def _load_or_create_index(self):
        """
        加载或创建FAISS索引
        """
        if self.index_path.exists() and (self.index_path / "index.faiss").exists():
            try:
                self.index = faiss.read_index(str(self.index_path / "index.faiss"))
                self._load_documents()
                logger.info(f"Loaded existing index from {self.index_path}")
            except Exception as e:
                logger.warning(f"Failed to load index: {e}, creating new index")
                self._create_new_index()
        else:
            self._create_new_index()

    def _create_new_index(self):
        """
        创建新的FAISS索引
        """
        self.index = faiss.IndexFlatL2(self.embedding_dimension)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.documents = []
        logger.info(f"Created new FAISS index at {self.index_path}")

    def _load_documents(self):
        """
        从本地文件加载文档存储
        """
        import pickle
        doc_store_path = self.index_path / "doc_store.pkl"
        if doc_store_path.exists():
            try:
                with open(doc_store_path, 'rb') as f:
                    self.documents = pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load document store: {e}")
                self.documents = []
        else:
            self.documents = []

    def _save_documents(self):
        """
        保存文档存储到本地文件
        """
        import pickle
        doc_store_path = self.index_path / "doc_store.pkl"
        self.index_path.mkdir(parents=True, exist_ok=True)
        with open(doc_store_path, 'wb') as f:
            pickle.dump(self.documents, f)

    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档到向量库
        """
        if not documents:
            return

        texts = [doc['content'] for doc in documents]
        embeddings = self.model.encode(texts)

        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        self.index.add(embeddings)
        self.documents.extend(documents)

        self._save_index()
        self._save_documents()
        logger.info(f"Added {len(documents)} documents to index")

    def _save_index(self):
        """
        保存FAISS索引到本地
        """
        faiss.write_index(self.index, str(self.index_path / "index.faiss"))

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        搜索最相关的文档
        """
        if self.index.ntotal == 0:
            logger.warning("Index is empty, no documents to search")
            return []

        query_embedding = self.model.encode([query])

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))

        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.documents):
                doc = self.documents[idx]
                similarity = 1 / (1 + distances[0][i])
                results.append({
                    **doc,
                    'score': float(distances[0][i]),
                    'similarity': float(similarity),
                    'rank': i + 1
                })

        return results

    def get_document_by_id(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """
        根据ID获取文档
        """
        if doc_id < len(self.documents):
            return self.documents[doc_id]
        return None

    def get_index_stats(self) -> Dict[str, Any]:
        """
        获取索引统计信息
        """
        return {
            'total_documents': len(self.documents),
            'index_size': self.index.ntotal,
            'dimension': self.embedding_dimension,
            'model_name': self.model_name,
            'model_path': str(EMBEDDING_MODEL_PATH / self.model_name)
        }

    def clear(self):
        """
        清空索引和文档存储
        """
        self.index.reset()
        self.documents = []
        self._save_index()
        self._save_documents()
        logger.info("Cleared all documents from index")
