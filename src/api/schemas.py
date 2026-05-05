from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class StockQueryRequest(BaseModel):
    ticker: str = Field(..., description="股票代码")
    period: str = Field("1y", description="时间周期")

class PortfolioRequest(BaseModel):
    tickers: List[str] = Field(..., description="股票代码列表")

class OptimizationRequest(BaseModel):
    tickers: List[str] = Field(..., description="股票代码列表")
    objective: str = Field("max_sharpe", description="优化目标")

class RAGQueryRequest(BaseModel):
    query: str = Field(..., description="查询问题")

class AgentQueryRequest(BaseModel):
    query: str = Field(..., description="用户查询")

class StockDataResponse(BaseModel):
    ticker: str
    price: Optional[float]
    price_change: Dict[str, float]
    market_cap: Optional[float]
    pe_ratio: Optional[float]
    pb_ratio: Optional[float]
    dividend_yield: Optional[float]
    beta: Optional[float]

class PortfolioRiskResponse(BaseModel):
    risk_score: int
    risk_level: str
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    expected_return: float

class OptimizationResponse(BaseModel):
    allocation: Dict[str, float]
    objective: str
    sharpe_ratio: Optional[float]
    volatility: Optional[float]

class RAGResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]

class AgentResponse(BaseModel):
    answer: str
    type: str
    tool_results: Optional[List[Dict[str, Any]]]
