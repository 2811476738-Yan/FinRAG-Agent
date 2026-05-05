import unittest
import numpy as np
from src.analysis.financial_analyzer import FinancialAnalyzer

class TestFinancialAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = FinancialAnalyzer()
    
    def test_calculate_sharpe_ratio(self):
        returns = [0.01, 0.02, -0.01, 0.015, 0.005]
        ratio = self.analyzer.calculate_sharpe_ratio(returns)
        self.assertIsInstance(ratio, float)
        self.assertGreater(ratio, 0)
    
    def test_calculate_max_drawdown(self):
        prices = [100, 110, 105, 95, 100, 115]
        dd = self.analyzer.calculate_max_drawdown(prices)
        self.assertIsInstance(dd, float)
        self.assertGreaterEqual(dd, 0)
        self.assertLessEqual(dd, 1)
    
    def test_calculate_beta(self):
        stock_returns = [0.01, 0.02, -0.01, 0.015]
        market_returns = [0.008, 0.015, -0.005, 0.01]
        beta = self.analyzer.calculate_beta(stock_returns, market_returns)
        self.assertIsInstance(beta, float)
    
    def test_analyze_pe_ratio(self):
        result = self.analyzer._analyze_pe_ratio(15)
        self.assertIn("fairly valued", result)
        
        result = self.analyzer._analyze_pe_ratio(25)
        self.assertIn("High P/E", result)

if __name__ == '__main__':
    unittest.main()
