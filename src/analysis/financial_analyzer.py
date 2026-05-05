import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from src.utils.logger import get_logger

logger = get_logger(__name__)

class FinancialAnalyzer:
    def calculate_sharpe_ratio(self, returns: List[float], risk_free_rate: float = 0.02) -> float:
        if not returns:
            return 0.0
        
        returns_array = np.array(returns)
        excess_returns = returns_array - risk_free_rate / 252
        
        if np.std(excess_returns) == 0:
            return 0.0
        
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns)
    
    def calculate_max_drawdown(self, prices: List[float]) -> float:
        if not prices:
            return 0.0
        
        prices_array = np.array(prices)
        peak = prices_array[0]
        max_dd = 0.0
        
        for price in prices_array[1:]:
            if price > peak:
                peak = price
            dd = (peak - price) / peak
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
    
    def calculate_beta(self, stock_returns: List[float], market_returns: List[float]) -> float:
        if len(stock_returns) < 2 or len(market_returns) < 2:
            return 1.0
        
        stock_returns = np.array(stock_returns).reshape(-1, 1)
        market_returns = np.array(market_returns).reshape(-1, 1)
        
        model = LinearRegression()
        model.fit(market_returns, stock_returns)
        
        return float(model.coef_[0][0])
    
    def evaluate_portfolio_risk(self, portfolio: Dict[str, Any]) -> Dict[str, Any]:
        tickers = list(portfolio.keys())
        weights = np.array([1.0 / len(tickers)] * len(tickers))
        
        returns = []
        for ticker in tickers:
            hist = portfolio[ticker].get('history', [])
            if hist:
                prices = [h['Close'] for h in hist if 'Close' in h]
                if len(prices) > 1:
                    ticker_returns = np.diff(prices) / prices[:-1]
                    returns.append(ticker_returns)
        
        if not returns:
            return {'risk_score': 50, 'risk_level': 'Medium'}
        
        returns_df = pd.DataFrame(dict(zip(tickers, returns))).dropna()
        
        cov_matrix = returns_df.cov() * 252
        portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
        portfolio_std = np.sqrt(portfolio_variance)
        
        avg_return = np.mean(returns_df.mean() * 252)
        sharpe_ratio = (avg_return - 0.02) / portfolio_std if portfolio_std > 0 else 0
        
        max_dd = max([self.calculate_max_drawdown(returns_df[ticker].cumsum() + 1) for ticker in tickers])
        
        risk_score = self._calculate_risk_score(portfolio_std, max_dd, sharpe_ratio)
        
        return {
            'risk_score': risk_score,
            'risk_level': self._get_risk_level(risk_score),
            'volatility': float(portfolio_std),
            'sharpe_ratio': float(sharpe_ratio),
            'max_drawdown': float(max_dd),
            'expected_return': float(avg_return)
        }
    
    def _calculate_risk_score(self, volatility: float, max_dd: float, sharpe_ratio: float) -> int:
        vol_score = min(volatility * 100, 100)
        dd_score = min(max_dd * 100, 100)
        sharpe_score = max(min(sharpe_ratio * 20, 100), 0)
        
        risk_score = int(0.4 * vol_score + 0.4 * dd_score + 0.2 * (100 - sharpe_score))
        return min(max(risk_score, 0), 100)
    
    def _get_risk_level(self, score: int) -> str:
        if score < 25:
            return 'Low'
        elif score < 50:
            return 'Low-Medium'
        elif score < 75:
            return 'Medium'
        elif score < 90:
            return 'Medium-High'
        else:
            return 'High'
    
    def analyze_stock_fundamentals(self, stock_data: Dict[str, Any]) -> Dict[str, Any]:
        metrics = {}
        
        pe_ratio = stock_data.get('pe_ratio')
        pb_ratio = stock_data.get('pb_ratio')
        dividend_yield = stock_data.get('dividend_yield')
        beta = stock_data.get('beta')
        
        if pe_ratio:
            metrics['pe_analysis'] = self._analyze_pe_ratio(pe_ratio)
        
        if pb_ratio:
            metrics['pb_analysis'] = self._analyze_pb_ratio(pb_ratio)
        
        if dividend_yield:
            metrics['dividend_analysis'] = self._analyze_dividend_yield(dividend_yield)
        
        if beta:
            metrics['beta_analysis'] = self._analyze_beta(beta)
        
        return metrics
    
    def _analyze_pe_ratio(self, pe: float) -> str:
        if pe < 10:
            return "市盈率偏低，或具备一定安全边际（需结合盈利质量判断）。"
        elif pe < 20:
            return "市盈率处于中等水平，估值相对中性。"
        elif pe < 30:
            return "市盈率偏高，或已反映较高增长预期，需关注业绩能否匹配。"
        else:
            return "市盈率很高，估值溢价与回撤风险均值得关注。"
    
    def _analyze_pb_ratio(self, pb: float) -> str:
        if pb < 1:
            return "市净率低于 1，相对账面资产较便宜（需关注资产质量与 ROE）。"
        elif pb < 2:
            return "市净率适中，价格与净资产关系较为均衡。"
        elif pb < 3:
            return "市净率偏高，市场或给予一定成长溢价。"
        else:
            return "市净率显著高于账面价值，溢价较大，对盈利与成长要求更高。"
    
    def _analyze_dividend_yield(self, yield_: float) -> str:
        if yield_ < 0.02:
            return "股息率较低，更偏成长或再投资风格。"
        elif yield_ < 0.04:
            return "股息率中等，有一定现金回报。"
        elif yield_ < 0.06:
            return "股息率较高，现金回报较可观（需关注可持续性）。"
        else:
            return "股息率很高，需重点评估盈利与分红是否长期可持续。"
    
    def _analyze_beta(self, beta: float) -> str:
        if beta < 0.8:
            return "波动率低于市场平均，相对偏稳健。"
        elif beta < 1.2:
            return "波动率接近市场平均水平。"
        elif beta < 1.5:
            return "波动率高于市场，价格弹性较大。"
        else:
            return "波动率显著高于市场，短期涨跌可能更剧烈。"
