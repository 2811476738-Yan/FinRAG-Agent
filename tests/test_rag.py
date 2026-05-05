import unittest
from unittest.mock import Mock, patch
from src.rag.vector_store import VectorStore

class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore('./test_index')
    
    def test_add_documents(self):
        docs = [
            {'content': 'Apple Inc. is a technology company', 'source': 'test1.txt'},
            {'content': 'Microsoft is a software company', 'source': 'test2.txt'}
        ]
        self.store.add_documents(docs)
        self.assertEqual(len(self.store.documents), 2)
    
    def test_search(self):
        docs = [
            {'content': 'Apple Inc. is a technology company', 'source': 'test1.txt'},
            {'content': 'Microsoft is a software company', 'source': 'test2.txt'}
        ]
        self.store.add_documents(docs)
        results = self.store.search('technology')
        self.assertGreater(len(results), 0)
    
    def test_get_index_stats(self):
        stats = self.store.get_index_stats()
        self.assertIn('total_documents', stats)
        self.assertIn('index_size', stats)

if __name__ == '__main__':
    unittest.main()
