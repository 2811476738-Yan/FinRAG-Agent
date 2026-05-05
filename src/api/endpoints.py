"""
API端点模块
支持本地模型的RAG和Agent接口
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, Any, List
from src.api.schemas import (
    StockQueryRequest,
    PortfolioRequest,
    OptimizationRequest,
    RAGQueryRequest,
    AgentQueryRequest,
    StockDataResponse,
    PortfolioRiskResponse,
    OptimizationResponse,
    RAGResponse,
    AgentResponse
)
from src.data.yfinance_integrator import YahooFinanceIntegrator
from src.analysis.financial_analyzer import FinancialAnalyzer
from src.analysis.portfolio_optimizer import PortfolioOptimizer
from src.rag.retrieval import RAGRetrieval
from src.agent.financial_agent import FinancialAgent, AgentExecutor
from src.agent.tools import (
    StockDataTool,
    PortfolioRiskTool,
    StockAnalysisTool,
    PortfolioOptimizationTool,
    RAGQueryTool
)
from config import settings

router = APIRouter()

yfinance_integrator = YahooFinanceIntegrator()
analyzer = FinancialAnalyzer()
optimizer = PortfolioOptimizer()

rag_retrieval = RAGRetrieval()

tools = [
    StockDataTool(yfinance_integrator),
    PortfolioRiskTool(yfinance_integrator, analyzer),
    StockAnalysisTool(yfinance_integrator, analyzer),
    PortfolioOptimizationTool(yfinance_integrator, optimizer),
    RAGQueryTool(rag_retrieval)
]

financial_agent = FinancialAgent(tools=tools)
agent_executor = AgentExecutor(financial_agent)

@router.post("/api/stock", response_model=StockDataResponse)
async def get_stock_data(request: StockQueryRequest):
    try:
        data = yfinance_integrator.get_stock_data(request.ticker, request.period)
        if not data:
            raise HTTPException(status_code=404, detail=f"无法获取股票 {request.ticker} 的数据")
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/portfolio/risk", response_model=PortfolioRiskResponse)
async def analyze_portfolio_risk(request: PortfolioRequest):
    try:
        portfolio = yfinance_integrator.get_portfolio_data(request.tickers)
        if not portfolio:
            raise HTTPException(status_code=404, detail="无法获取投资组合数据")
        return analyzer.evaluate_portfolio_risk(portfolio)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/portfolio/optimize", response_model=OptimizationResponse)
async def optimize_portfolio(request: OptimizationRequest):
    try:
        portfolio = yfinance_integrator.get_portfolio_data(request.tickers)

        returns_data = []
        valid_tickers = []

        for ticker in request.tickers:
            if ticker in portfolio:
                hist = portfolio[ticker].get('history', [])
                if hist:
                    import pandas as pd
                    prices = [h['Close'] for h in hist if 'Close' in h]
                    if len(prices) > 1:
                        returns = pd.Series(prices).pct_change().dropna()
                        returns_data.append(returns)
                        valid_tickers.append(ticker)

        if not returns_data:
            raise HTTPException(status_code=404, detail="无法获取足够的股票数据进行优化")

        returns_df = pd.DataFrame(dict(zip(valid_tickers, returns_data))).dropna()

        if request.objective == 'max_sharpe':
            weights, sharpe_ratio = optimizer.optimize_max_sharpe(returns_df)
            return {
                'allocation': dict(zip(valid_tickers, weights)),
                'objective': request.objective,
                'sharpe_ratio': float(sharpe_ratio),
                'volatility': None
            }
        else:
            weights, volatility = optimizer.optimize_min_volatility(returns_df)
            return {
                'allocation': dict(zip(valid_tickers, weights)),
                'objective': request.objective,
                'sharpe_ratio': None,
                'volatility': float(volatility)
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/rag/query", response_model=RAGResponse)
async def query_rag(request: RAGQueryRequest):
    try:
        return rag_retrieval.answer(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/agent/query", response_model=AgentResponse)
async def query_agent(request: AgentQueryRequest):
    try:
        return agent_executor.execute(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/tools")
async def get_tools():
    try:
        tools_info = []
        for tool in tools:
            tools_info.append({
                'name': tool.name(),
                'description': tool.description()
            })
        return {'tools': tools_info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/rag/stats")
async def get_rag_stats():
    try:
        return rag_retrieval.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
