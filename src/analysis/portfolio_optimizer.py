import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from scipy.optimize import minimize
from src.utils.logger import get_logger

logger = get_logger(__name__)

class PortfolioOptimizer:
    def __init__(self):
        self.risk_free_rate = 0.02
    
    def optimize_max_sharpe(self, returns_df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        num_assets = len(returns_df.columns)
        args = (returns_df, self.risk_free_rate)
        
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        
        initial_weights = np.array([1.0 / num_assets] * num_assets)
        
        result = minimize(
            self._negative_sharpe_ratio,
            initial_weights,
            args=args,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        optimal_weights = result.x
        sharpe_ratio = -result.fun
        
        return optimal_weights, sharpe_ratio
    
    def optimize_min_volatility(self, returns_df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        num_assets = len(returns_df.columns)
        args = (returns_df,)
        
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        
        initial_weights = np.array([1.0 / num_assets] * num_assets)
        
        result = minimize(
            self._portfolio_volatility,
            initial_weights,
            args=args,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        optimal_weights = result.x
        volatility = result.fun
        
        return optimal_weights, volatility
    
    def optimize_constrained(self, returns_df: pd.DataFrame, constraints: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        num_assets = len(returns_df.columns)
        args = (returns_df,)
        
        default_constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
        
        if 'max_weight' in constraints:
            for i in range(num_assets):
                default_constraints.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i: constraints['max_weight'] - x[i]
                })
        
        if 'min_weight' in constraints:
            for i in range(num_assets):
                default_constraints.append({
                    'type': 'ineq',
                    'fun': lambda x, i=i: x[i] - constraints['min_weight']
                })
        
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_weights = np.array([1.0 / num_assets] * num_assets)
        
        objective_func = self._negative_sharpe_ratio if constraints.get('objective') == 'sharpe' else self._portfolio_volatility
        args = (returns_df, self.risk_free_rate) if constraints.get('objective') == 'sharpe' else (returns_df,)
        
        result = minimize(
            objective_func,
            initial_weights,
            args=args,
            method='SLSQP',
            bounds=bounds,
            constraints=default_constraints
        )
        
        return result.x, -result.fun if constraints.get('objective') == 'sharpe' else result.fun
    
    def generate_efficient_frontier(self, returns_df: pd.DataFrame, num_points: int = 20) -> List[Dict[str, Any]]:
        frontier = []
        target_returns = np.linspace(returns_df.mean().min() * 252, returns_df.mean().max() * 252, num_points)
        
        for target_return in target_returns:
            weights, volatility = self._optimize_for_target_return(returns_df, target_return)
            if weights is not None:
                frontier.append({
                    'return': float(target_return),
                    'volatility': float(volatility),
                    'sharpe_ratio': float((target_return - self.risk_free_rate) / volatility) if volatility > 0 else 0,
                    'weights': dict(zip(returns_df.columns, weights))
                })
        
        return frontier
    
    def _negative_sharpe_ratio(self, weights: np.ndarray, returns_df: pd.DataFrame, risk_free_rate: float) -> float:
        portfolio_return = np.sum(returns_df.mean() * weights) * 252
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(returns_df.cov() * 252, weights)))
        
        if portfolio_std == 0:
            return 0.0
        
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_std
        return -sharpe_ratio
    
    def _portfolio_volatility(self, weights: np.ndarray, returns_df: pd.DataFrame) -> float:
        return np.sqrt(np.dot(weights.T, np.dot(returns_df.cov() * 252, weights)))
    
    def _optimize_for_target_return(self, returns_df: pd.DataFrame, target_return: float) -> Tuple[Optional[np.ndarray], Optional[float]]:
        num_assets = len(returns_df.columns)
        args = (returns_df, target_return)
        
        constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x, returns_df=returns_df, target_return=target_return: 
             np.sum(returns_df.mean() * x) * 252 - target_return}
        ]
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_weights = np.array([1.0 / num_assets] * num_assets)
        
        try:
            result = minimize(
                self._portfolio_volatility,
                initial_weights,
                args=(returns_df,),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                return result.x, result.fun
            else:
                return None, None
        except Exception as e:
            logger.error(f"Optimization failed: {str(e)}")
            return None, None
