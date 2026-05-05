import unittest
import pandas as pd
import numpy as np
from src.analysis.portfolio_optimizer import PortfolioOptimizer

class TestPortfolioOptimizer(unittest.TestCase):
    def setUp(self):
        self.optimizer = PortfolioOptimizer()
        
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=100)
        returns = pd.DataFrame({
            'AAPL': np.random.normal(0.001, 0.02, 100),
            'GOOGL': np.random.normal(0.0008, 0.018, 100),
            'MSFT': np.random.normal(0.0012, 0.022, 100)
        }, index=dates)
        self.returns_df = returns
    
    def test_optimize_max_sharpe(self):
        weights, sharpe_ratio = self.optimizer.optimize_max_sharpe(self.returns_df)
        self.assertEqual(len(weights), 3)
        self.assertAlmostEqual(np.sum(weights), 1.0, places=5)
        self.assertGreater(sharpe_ratio, 0)
    
    def test_optimize_min_volatility(self):
        weights, volatility = self.optimizer.optimize_min_volatility(self.returns_df)
        self.assertEqual(len(weights), 3)
        self.assertAlmostEqual(np.sum(weights), 1.0, places=5)
        self.assertGreater(volatility, 0)
    
    def test_generate_efficient_frontier(self):
        frontier = self.optimizer.generate_efficient_frontier(self.returns_df, num_points=5)
        self.assertEqual(len(frontier), 5)
        self.assertIn('return', frontier[0])
        self.assertIn('volatility', frontier[0])

if __name__ == '__main__':
    unittest.main()
