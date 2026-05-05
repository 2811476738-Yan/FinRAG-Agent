import os
import re
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from bs4 import BeautifulSoup
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DocumentLoader:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.supported_extensions = ['.txt', '.csv', '.json', '.html']
    
    def load_documents(self) -> List[Dict[str, Any]]:
        documents = []
        if not self.data_dir.exists():
            logger.warning(f"Data directory {self.data_dir} does not exist")
            return documents
        
        for file_path in self.data_dir.rglob('*'):
            if file_path.suffix.lower() in self.supported_extensions:
                try:
                    doc = self._load_file(file_path)
                    if doc:
                        documents.append(doc)
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {str(e)}")
        
        logger.info(f"Loaded {len(documents)} documents")
        return documents
    
    def _load_file(self, file_path: Path) -> Dict[str, Any]:
        ext = file_path.suffix.lower()
        
        if ext == '.txt':
            return self._load_txt(file_path)
        elif ext == '.csv':
            return self._load_csv(file_path)
        elif ext == '.json':
            return self._load_json(file_path)
        elif ext == '.html':
            return self._load_html(file_path)
        return None
    
    def _load_txt(self, file_path: Path) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return {
            'source': str(file_path),
            'content': content,
            'type': 'text',
            'title': file_path.stem
        }
    
    def _load_csv(self, file_path: Path) -> Dict[str, Any]:
        df = pd.read_csv(file_path)
        content = df.to_string()
        return {
            'source': str(file_path),
            'content': content,
            'type': 'csv',
            'title': file_path.stem,
            'dataframe': df.to_dict('records')
        }
    
    def _load_json(self, file_path: Path) -> Dict[str, Any]:
        import json
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {
            'source': str(file_path),
            'content': json.dumps(data, indent=2, ensure_ascii=False),
            'type': 'json',
            'title': file_path.stem,
            'data': data
        }
    
    def _load_html(self, file_path: Path) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
        content = soup.get_text(separator='\n', strip=True)
        return {
            'source': str(file_path),
            'content': content,
            'type': 'html',
            'title': soup.title.string if soup.title else file_path.stem
        }

class FinancialDocumentParser:
    def __init__(self):
        self.price_pattern = re.compile(r'¥?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)')
        self.date_pattern = re.compile(r'(\d{4})[-/](\d{1,2})[-/](\d{1,2})')
        self.percent_pattern = re.compile(r'(\d+(?:\.\d+)?)%')
        self.ticker_pattern = re.compile(r'\b[A-Z]{2,5}\b')
    
    def parse_financial_data(self, content: str) -> Dict[str, Any]:
        matches = {
            'prices': self.price_pattern.findall(content),
            'dates': self.date_pattern.findall(content),
            'percentages': self.percent_pattern.findall(content),
            'tickers': self.ticker_pattern.findall(content)
        }
        return matches
    
    def extract_key_metrics(self, content: str) -> Dict[str, Any]:
        metrics = {}
        
        pe_match = re.search(r'市盈率[：:]?\s*([\d.]+)', content)
        if pe_match:
            metrics['pe_ratio'] = float(pe_match.group(1))
        
        pb_match = re.search(r'市净率[：:]?\s*([\d.]+)', content)
        if pb_match:
            metrics['pb_ratio'] = float(pb_match.group(1))
        
        revenue_match = re.search(r'营业收入[：:]?\s*([\d.,]+)', content)
        if revenue_match:
            metrics['revenue'] = self._parse_number(revenue_match.group(1))
        
        profit_match = re.search(r'净利润[：:]?\s*([\d.,]+)', content)
        if profit_match:
            metrics['net_profit'] = self._parse_number(profit_match.group(1))
        
        return metrics
    
    def _parse_number(self, num_str: str) -> float:
        return float(num_str.replace(',', ''))
