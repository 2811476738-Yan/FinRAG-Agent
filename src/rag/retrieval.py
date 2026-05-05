"""
本地RAG检索模块
使用本地Embedding模型进行向量检索
使用本地LLM模型生成回答
"""

from typing import List, Dict, Any, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from src.utils.logger import get_logger
from src.rag.vector_store import VectorStore
from config import INDEX_PATH, LLM_MODEL_PATH, DOCUMENTS_PATH
from config.local_config import RAG_CONFIG, LLM_GENERATION_CONFIG

logger = get_logger(__name__)

class LocalLLM:
    """
    本地LLM包装类
    支持GPT4All本地模型
    """

    def __init__(self, model_path: str, model_name: str = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"):
        self.model_path = model_path
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """
        加载本地LLM模型
        """
        try:
            from gpt4all import GPT4All
            model_path = LLM_MODEL_PATH / self.model_name
            if model_path.exists():
                logger.info(f"Loading local LLM from: {model_path}")
                self.model = GPT4All(
                    model_name=self.model_name,
                    model_path=str(LLM_MODEL_PATH),
                    allow_download=False,
                )
            else:
                logger.warning(f"Model file not found: {model_path}, using fallback")
                self.model = None
        except ImportError:
            logger.warning("gpt4all not installed, LLM functionality will be limited")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            self.model = None

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        """
        使用本地LLM生成回答
        """
        if self.model is None:
            return "本地LLM模型未加载，请确保已正确安装并下载模型。"

        try:
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n用户: {prompt}\n\n助手:"
            else:
                full_prompt = f"用户: {prompt}\n\n助手:"

            response = self.model.generate(full_prompt, max_tokens=512, temp=0.3, repeat_penalty=1.2)
            return response.strip()
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return f"生成回答时出错: {str(e)}"

class RAGRetrieval:
    """
    本地RAG检索类
    使用本地向量库和本地LLM进行检索增强生成
    """

    def __init__(self):
        self.vector_store = None
        self.llm = None
        self._init_components()

    def _init_components(self):
        """
        初始化向量存储和LLM
        """
        logger.info("Initializing RAG components...")

        logger.info(f"Loading vector store from: {INDEX_PATH}")
        self.vector_store = VectorStore(str(INDEX_PATH))

        logger.info(f"Loading LLM from: {LLM_MODEL_PATH}")
        self.llm = LocalLLM(str(LLM_MODEL_PATH))

        self._init_prompt()
        logger.info("RAG components initialized successfully")

    def _init_prompt(self):
        """
        初始化提示模板
        """
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
你是一个专业的金融投资分析师。请根据以下参考文档，用中文回答用户的问题。

参考文档：
{context}

用户问题：{question}

请提供详细、准确的回答。如果参考文档中有相关信息，请引用具体数据。
如果文档中没有相关信息，请基于你的金融知识提供一般性建议。

回答：
"""
        )

    def build_vector_store(self, documents: List[Dict[str, Any]]):
        """
        从文档列表构建向量存储
        """
        if not documents:
            logger.warning("No documents provided to build vector store")
            return

        texts = [doc['content'] for doc in documents]
        metadatas = [{k: v for k, v in doc.items() if k != 'content'} for doc in documents]

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

        split_texts = []
        split_metadatas = []

        for i, text in enumerate(texts):
            chunks = text_splitter.split_text(text)
            split_texts.extend(chunks)
            split_metadatas.extend([metadatas[i]] * len(chunks))

        docs_to_add = [
            {'content': text, **meta}
            for text, meta in zip(split_texts, split_metadatas)
        ]

        self.vector_store.add_documents(docs_to_add)
        logger.info(f"Built vector store with {len(split_texts)} chunks")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        检索最相关的文档
        """
        if not self.vector_store:
            logger.warning("Vector store not initialized")
            return []

        if top_k is None:
            top_k = RAG_CONFIG.get('top_k', 5)

        results = self.vector_store.search(query, top_k=top_k)
        logger.info(f"Retrieved {len(results)} documents for query: {query}")
        return results

    def answer(self, query: str, top_k: int = None) -> Dict[str, Any]:
        """
        使用RAG生成回答
        """
        if not top_k:
            top_k = RAG_CONFIG.get('top_k', 5)

        retrieved_docs = self.retrieve(query, top_k)

        if not retrieved_docs:
            logger.warning("No relevant documents found")
            return {
                'answer': "抱歉，我在知识库中没有找到与您问题相关的文档。请尝试重新表述您的问题。",
                'sources': []
            }

        context_parts = []
        for i, doc in enumerate(retrieved_docs):
            source = doc.get('source', 'Unknown')
            title = doc.get('title', 'Untitled')
            content = doc.get('content', '')
            score = doc.get('score', 0)

            context_parts.append(
                f"[文档{i+1}] 来源: {source} | 标题: {title} | 相关度: {score:.4f}\n{content}"
            )

        context = "\n\n".join(context_parts)

        system_prompt = LLM_GENERATION_CONFIG.get('system_prompt', '')

        prompt = self.prompt_template.format(context=context, question=query)

        answer = self.llm.generate(prompt, system_prompt=system_prompt)

        sources = []
        for doc in retrieved_docs:
            sources.append({
                'content': doc.get('content', '')[:500],
                'source': doc.get('source', ''),
                'title': doc.get('title', ''),
                'score': doc.get('score', 0)
            })

        return {
            'answer': answer,
            'sources': sources,
            'num_sources': len(sources)
        }

    def hybrid_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        混合检索（语义+关键词）
        """
        semantic_results = self.retrieve(query, top_k)

        keyword_results = []
        if self.vector_store and hasattr(self.vector_store, 'search'):
            keyword_results = self.vector_store.search(query, top_k=top_k)

        combined = []
        seen_content = set()

        for result in semantic_results:
            if result['content'] not in seen_content:
                seen_content.add(result['content'])
                combined.append(result)

        for doc in keyword_results:
            if doc['content'] not in seen_content:
                seen_content.add(doc['content'])
                combined.append({
                    **doc,
                    'score': 0.0
                })

        return combined[:top_k]

    def get_stats(self) -> Dict[str, Any]:
        """
        获取RAG系统统计信息
        """
        if self.vector_store:
            vector_stats = self.vector_store.get_index_stats()
        else:
            vector_stats = {}

        return {
            'vector_store': vector_stats,
            'llm_model': self.llm.model_name if self.llm else None,
            'llm_loaded': self.llm.model is not None if self.llm else False
        }
