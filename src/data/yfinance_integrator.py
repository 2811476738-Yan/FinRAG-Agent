import logging
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

import yfinance as yf
import pandas as pd
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 默认较短：Yahoo 在国内常不可用，久等像“卡死”。可用环境变量加大：FINRAG_YFINANCE_TIMEOUT=45
# yfinance 一次 history 可能发多轮 HTTP，单次 timeout 会叠加；用总墙钟时间强制结束：FINRAG_YFINANCE_WALL_SEC=20
# 完全跳过外网：FINRAG_SKIP_YAHOO=1（仅用内置演示数据）
YFINANCE_REQUEST_TIMEOUT = float(os.environ.get("FINRAG_YFINANCE_TIMEOUT", "15"))
YFINANCE_WALL_SEC = float(os.environ.get("FINRAG_YFINANCE_WALL_SEC", "20"))


def _env_skip_yahoo() -> bool:
    return os.environ.get("FINRAG_SKIP_YAHOO", "").strip().lower() in ("1", "true", "yes", "on")

class YahooFinanceIntegrator:
    def __init__(self):
        self.cache = {}
        self.cache_expiry = timedelta(hours=1)
        # 超时后 yfinance 常在后台线程里继续跑并打 ERROR，会混在交互的 >>> 之后；压低其日志级别。
        logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    
    def get_stock_data(self, ticker: str, period: str = '1y') -> Optional[Dict[str, Any]]:
        cache_key = f"{ticker}_{period}"
        if cache_key in self.cache:
            timestamp, data = self.cache[cache_key]
            if datetime.now() - timestamp < self.cache_expiry:
                return data

        if _env_skip_yahoo():
            logger.info("FINRAG_SKIP_YAHOO 已开启，跳过 Yahoo：%s", ticker)
            return self._get_fallback_data(ticker)

        logger.info(
            "请求 Yahoo Finance：%s（单次 HTTP 超时 %.0f 秒，全程最多约 %.0f 秒，否则演示数据）",
            ticker,
            YFINANCE_REQUEST_TIMEOUT,
            YFINANCE_WALL_SEC,
        )

        def _yahoo_pull() -> Optional[Dict[str, Any]]:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(period=period, timeout=YFINANCE_REQUEST_TIMEOUT)
                if hist.empty:
                    return None
                info = stock.info
                return {
                    'ticker': ticker,
                    'price': hist['Close'].iloc[-1] if not hist.empty else None,
                    'price_change': self._calculate_price_change(hist),
                    'market_cap': info.get('marketCap'),
                    'pe_ratio': info.get('trailingPE'),
                    'pb_ratio': info.get('priceToBook'),
                    'dividend_yield': info.get('dividendYield'),
                    'beta': info.get('beta'),
                    'earnings_per_share': info.get('trailingEps'),
                    '52_week_high': info.get('fiftyTwoWeekHigh'),
                    '52_week_low': info.get('fiftyTwoWeekLow'),
                    'volume': hist['Volume'].iloc[-1] if not hist.empty else None,
                    'history': hist.reset_index().to_dict('records'),
                    'info': info,
                }
            except Exception as e:
                logger.error("Error fetching data for %s: %s", ticker, e)
                return None

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_yahoo_pull)
        try:
            result = future.result(timeout=YFINANCE_WALL_SEC)
        except FuturesTimeout:
            logger.warning(
                "Yahoo 超出总等待时间（%.0f 秒），后台请求仍可能继续；改用演示数据：%s",
                YFINANCE_WALL_SEC,
                ticker,
            )
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)
            return self._get_fallback_data(ticker)

        executor.shutdown(wait=True)

        if not result:
            logger.warning("No data found for ticker: %s, using fallback data", ticker)
            return self._get_fallback_data(ticker)

        self.cache[cache_key] = (datetime.now(), result)
        return result

    def _get_fallback_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Fallback mock data when network fails"""
        fallback = {
            'AAPL': {'price': 178.50, 'market_cap': 2800000000000, 'pe_ratio': 28.5, 'beta': 1.2, 'dividend_yield': 0.0052},
            'MSFT': {'price': 378.50, 'market_cap': 2810000000000, 'pe_ratio': 35.2, 'beta': 0.9, 'dividend_yield': 0.0074},
            'GOOGL': {'price': 141.50, 'market_cap': 1780000000000, 'pe_ratio': 25.8, 'beta': 1.05, 'dividend_yield': 0.0},
            'TSLA': {'price': 248.50, 'market_cap': 790000000000, 'pe_ratio': 72.5, 'beta': 2.0, 'dividend_yield': 0.0},
            'NVDA': {'price': 495.50, 'market_cap': 1220000000000, 'pe_ratio': 65.8, 'beta': 1.7, 'dividend_yield': 0.0003},
            'AMZN': {'price': 178.50, 'market_cap': 1850000000000, 'pe_ratio': 58.2, 'beta': 1.15, 'dividend_yield': 0.0},
            'META': {'price': 505.50, 'market_cap': 1300000000000, 'pe_ratio': 33.5, 'beta': 1.25, 'dividend_yield': 0.0},
            'JPM': {'price': 198.50, 'market_cap': 570000000000, 'pe_ratio': 11.5, 'beta': 1.1, 'dividend_yield': 0.024},
        }
        if ticker.upper() in fallback:
            data = fallback[ticker.upper()]
            logger.info(f"Using fallback data for {ticker}")
            return {
                'ticker': ticker.upper(),
                'price': data['price'],
                'price_change': {'daily': 1.2, 'weekly': 3.5, 'monthly': 8.2},
                'market_cap': data['market_cap'],
                'pe_ratio': data['pe_ratio'],
                'pb_ratio': data['price'] / 15,
                'dividend_yield': data['dividend_yield'],
                'beta': data['beta'],
                'earnings_per_share': data['price'] / data['pe_ratio'],
                '52_week_high': data['price'] * 1.2,
                '52_week_low': data['price'] * 0.75,
                'volume': 50000000,
                'info': {'note': 'Fallback data due to network timeout'}
            }
        return None
    
    def get_portfolio_data(self, tickers: list) -> Dict[str, Any]:
        portfolio = {}
        for ticker in tickers:
            data = self.get_stock_data(ticker)
            if data:
                portfolio[ticker] = data
        return portfolio
    
    def _calculate_price_change(self, hist: pd.DataFrame) -> Dict[str, float]:
        if hist.empty or len(hist) < 2:
            return {'daily': 0, 'weekly': 0, 'monthly': 0}
        
        latest = hist['Close'].iloc[-1]
        daily_change = ((latest - hist['Close'].iloc[-2]) / hist['Close'].iloc[-2]) * 100
        
        week_ago = max(0, len(hist) - 5)
        weekly_change = ((latest - hist['Close'].iloc[week_ago]) / hist['Close'].iloc[week_ago]) * 100
        
        month_ago = max(0, len(hist) - 20)
        monthly_change = ((latest - hist['Close'].iloc[month_ago]) / hist['Close'].iloc[month_ago]) * 100
        
        return {
            'daily': round(daily_change, 2),
            'weekly': round(weekly_change, 2),
            'monthly': round(monthly_change, 2)
        }
    
    def get_fundamental_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            fundamentals = {
                'sector': info.get('sector'),
                'industry': info.get('industry'),
                'employees': info.get('fullTimeEmployees'),
                'website': info.get('website'),
                'business_summary': info.get('longBusinessSummary'),
                'address': info.get('address1'),
                'city': info.get('city'),
                'state': info.get('state'),
                'country': info.get('country'),
                'phone': info.get('phone'),
                'ceo': info.get('companyOfficers')[0]['name'] if info.get('companyOfficers') else None,
                'founded': info.get('foundedYear')
            }
            
            return fundamentals
        except Exception as e:
            logger.error(f"Error fetching fundamentals for {ticker}: {str(e)}")
            return self._get_fallback_fundamentals(ticker)

    def _get_fallback_fundamentals(self, ticker: str) -> Dict[str, Any]:
        fallback_fundamentals = {
            'AAPL': {'sector': 'Technology', 'industry': 'Consumer Electronics', 'employees': 164000, 'ceo': 'Tim Cook', 'founded': 1976},
            'MSFT': {'sector': 'Technology', 'industry': 'Software', 'employees': 221000, 'ceo': 'Satya Nadella', 'founded': 1975},
            'GOOGL': {'sector': 'Technology', 'industry': 'Internet Content', 'employees': 182000, 'ceo': 'Sundar Pichai', 'founded': 2015},
            'TSLA': {'sector': 'Automotive', 'industry': 'Electric Vehicles', 'employees': 140000, 'ceo': 'Elon Musk', 'founded': 2003},
            'NVDA': {'sector': 'Technology', 'industry': 'Semiconductors', 'employees': 29600, 'ceo': 'Jensen Huang', 'founded': 1993},
        }
        ticker_upper = ticker.upper()
        if ticker_upper in fallback_fundamentals:
            return {
                'sector': fallback_fundamentals[ticker_upper]['sector'],
                'industry': fallback_fundamentals[ticker_upper]['industry'],
                'employees': fallback_fundamentals[ticker_upper]['employees'],
                'ceo': fallback_fundamentals[ticker_upper]['ceo'],
                'founded': fallback_fundamentals[ticker_upper]['founded'],
                'business_summary': f'{ticker_upper}是一家知名的上市公司',
                'note': 'Fallback data due to network timeout'
            }
        return {'error': f'No fallback data for {ticker}'}
