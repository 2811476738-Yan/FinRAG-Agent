from typing import Dict, Any, List, Optional
from src.agent.base_agent import Tool
from src.data.yfinance_integrator import YahooFinanceIntegrator
from src.analysis.financial_analyzer import FinancialAnalyzer
from src.analysis.portfolio_optimizer import PortfolioOptimizer
from src.rag.retrieval import RAGRetrieval
import pandas as pd

class StockDataTool(Tool):
    def __init__(self, yfinance_integrator: YahooFinanceIntegrator):
        self.yfinance_integrator = yfinance_integrator
    
    def name(self) -> str:
        return "get_stock_data"
    
    def description(self) -> str:
        return "获取股票实时数据和基本面信息。参数：ticker（股票代码，如AAPL），period（时间周期，默认1y）"
    
    def execute(self, **kwargs) -> Any:
        ticker = kwargs.get('ticker')
        period = kwargs.get('period', '1y')
        
        if not ticker:
            return {'error': '缺少必要参数: ticker'}
        
        return self.yfinance_integrator.get_stock_data(ticker, period)

class PortfolioRiskTool(Tool):
    def __init__(self, yfinance_integrator: YahooFinanceIntegrator, analyzer: FinancialAnalyzer):
        self.yfinance_integrator = yfinance_integrator
        self.analyzer = analyzer
    
    def name(self) -> str:
        return "analyze_portfolio_risk"
    
    def description(self) -> str:
        return "分析投资组合风险。参数：tickers（股票代码列表，如[AAPL, GOOGL, MSFT]）"
    
    def execute(self, **kwargs) -> Any:
        tickers = kwargs.get('tickers')
        
        if not tickers:
            return {'error': '缺少必要参数: tickers'}
        
        portfolio = self.yfinance_integrator.get_portfolio_data(tickers)
        return self.analyzer.evaluate_portfolio_risk(portfolio)

class StockAnalysisTool(Tool):
    def __init__(self, yfinance_integrator: YahooFinanceIntegrator, analyzer: FinancialAnalyzer):
        self.yfinance_integrator = yfinance_integrator
        self.analyzer = analyzer
    
    def name(self) -> str:
        return "analyze_stock"
    
    def description(self) -> str:
        return "分析股票基本面指标。参数：ticker（股票代码）"
    
    def execute(self, **kwargs) -> Any:
        ticker = kwargs.get('ticker')
        
        if not ticker:
            return {'error': '缺少必要参数: ticker'}
        
        stock_data = self.yfinance_integrator.get_stock_data(ticker)
        if not stock_data:
            return {'error': f'无法获取股票 {ticker} 的数据'}
        
        analysis = self.analyzer.analyze_stock_fundamentals(stock_data)
        return {'stock_data': stock_data, 'analysis': analysis}

class PortfolioOptimizationTool(Tool):
    def __init__(self, yfinance_integrator: YahooFinanceIntegrator, optimizer: PortfolioOptimizer):
        self.yfinance_integrator = yfinance_integrator
        self.optimizer = optimizer
    
    def name(self) -> str:
        return "optimize_portfolio"
    
    def description(self) -> str:
        return "优化投资组合配置。参数：tickers（股票代码列表），objective（目标：max_sharpe 或 min_volatility）"
    
    def execute(self, **kwargs) -> Any:
        tickers = kwargs.get('tickers')
        objective = kwargs.get('objective', 'max_sharpe')
        
        if not tickers:
            return {'error': '缺少必要参数: tickers'}
        
        portfolio = self.yfinance_integrator.get_portfolio_data(tickers)
        
        returns_data = []
        valid_tickers = []
        
        for ticker in tickers:
            if ticker in portfolio:
                hist = portfolio[ticker].get('history', [])
                if hist:
                    prices = [h['Close'] for h in hist if 'Close' in h]
                    if len(prices) > 1:
                        returns = pd.Series(prices).pct_change().dropna()
                        returns_data.append(returns)
                        valid_tickers.append(ticker)
        
        if not returns_data:
            return {'error': '无法获取足够的股票数据进行优化'}
        
        returns_df = pd.DataFrame(dict(zip(valid_tickers, returns_data))).dropna()
        
        if objective == 'max_sharpe':
            weights, sharpe_ratio = self.optimizer.optimize_max_sharpe(returns_df)
        else:
            weights, volatility = self.optimizer.optimize_min_volatility(returns_df)
        
        allocation = dict(zip(valid_tickers, weights))
        
        return {
            'allocation': allocation,
            'objective': objective,
            'sharpe_ratio': float(sharpe_ratio) if objective == 'max_sharpe' else None,
            'volatility': float(volatility) if objective != 'max_sharpe' else None
        }

class RAGQueryTool(Tool):
    def __init__(self, rag_retrieval: RAGRetrieval):
        self.rag_retrieval = rag_retrieval
    
    def name(self) -> str:
        return "query_document"
    
    def description(self) -> str:
        return "查询金融文档知识库。参数：query（查询问题）"
    
    def execute(self, **kwargs) -> Any:
        query = kwargs.get('query')
        
        if not query:
            return {'error': '缺少必要参数: query'}
        
        return self.rag_retrieval.answer(query)
