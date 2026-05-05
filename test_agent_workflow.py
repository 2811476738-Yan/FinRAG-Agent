#!/usr/bin/env python3
"""测试Agent工作流程并展示运行日志"""

import sys
sys.path.insert(0, '.')

from src.data.yfinance_integrator import YahooFinanceIntegrator
from src.analysis.financial_analyzer import FinancialAnalyzer
from src.analysis.portfolio_optimizer import PortfolioOptimizer

def print_log(message, level="INFO"):
    """打印日志信息"""
    levels = {
        "INFO": "ℹ️",
        "SUCCESS": "✅",
        "WARNING": "⚠️",
        "ERROR": "❌",
        "DEBUG": "🔍"
    }
    print(f"[{levels.get(level, 'ℹ️')}] {message}")

def main():
    print("="*80)
    print("🚀 FinRAG Agent 工作流程演示")
    print("="*80)
    
    # 初始化组件
    print("\n📦 初始化核心组件...")
    
    print_log("初始化Yahoo Finance数据集成器", "INFO")
    yfinance_integrator = YahooFinanceIntegrator()
    
    print_log("初始化金融分析器 (夏普比率、Beta、最大回撤计算)", "INFO")
    analyzer = FinancialAnalyzer()
    
    print_log("初始化投资组合优化器 (最大化夏普/最小化波动)", "INFO")
    optimizer = PortfolioOptimizer()
    
    print("\n" + "="*80)
    print("🔧 工具注册清单")
    print("="*80)
    
    tools_info = [
        {
            "name": "get_stock_data",
            "description": "获取股票实时数据和基本面信息",
            "parameters": ["ticker (股票代码)", "period (时间周期)"]
        },
        {
            "name": "analyze_portfolio_risk",
            "description": "分析投资组合风险指标",
            "parameters": ["tickers (股票代码列表)"]
        },
        {
            "name": "analyze_stock",
            "description": "分析股票基本面指标",
            "parameters": ["ticker (股票代码)"]
        },
        {
            "name": "optimize_portfolio",
            "description": "优化投资组合配置",
            "parameters": ["tickers (股票代码列表)", "objective (max_sharpe/min_volatility)"]
        },
        {
            "name": "query_document",
            "description": "查询金融文档知识库",
            "parameters": ["query (查询问题)"]
        }
    ]
    
    for tool in tools_info:
        print(f"\n📌 {tool['name']}")
        print(f"   描述: {tool['description']}")
        print(f"   参数: {', '.join(tool['parameters'])}")
    
    print("\n" + "="*80)
    print("🔄 Agent完整工作流程")
    print("="*80)
    
    workflow_steps = [
        {
            "step": 1,
            "title": "理解用户意图",
            "description": "LLM分析用户问题，判断是否需要调用工具",
            "example": "用户问: '分析AAPL和MSFT的投资组合风险'"
        },
        {
            "step": 2,
            "title": "选择工具",
            "description": "根据问题选择合适的工具",
            "example": "选择: analyze_portfolio_risk"
        },
        {
            "step": 3,
            "title": "执行工具调用",
            "description": "调用工具获取实时数据并计算",
            "example": "调用: analyze_portfolio_risk(tickers=['AAPL', 'MSFT'])"
        },
        {
            "step": 4,
            "title": "生成回答",
            "description": "LLM总结工具执行结果，用自然语言回复用户",
            "example": "总结: 风险评分65/100，夏普比率1.25..."
        }
    ]
    
    for step in workflow_steps:
        print(f"\n🔹 步骤 {step['step']}: {step['title']}")
        print(f"   └─ {step['description']}")
        print(f"       示例: {step['example']}")
    
    print("\n" + "="*80)
    print("📊 实战演示: 获取股票数据")
    print("="*80)
    
    print("\n📈 正在获取 AAPL 的股票数据...")
    try:
        stock_data = yfinance_integrator.get_stock_data("AAPL", "1y")
        if stock_data:
            print("\n✅ 成功获取数据:")
            print("-"*60)
            print(f"   股票代码: {stock_data['ticker']}")
            print(f"   当前价格: ${stock_data['price']:.2f}")
            print(f"   日涨幅: {stock_data['price_change']['daily']:.2f}%")
            print(f"   市盈率(PE): {stock_data['pe_ratio']:.2f}")
            print(f"   市净率(PB): {stock_data['pb_ratio']:.2f}")
            print(f"   市值: ${stock_data['market_cap'] / 1e9:.2f}B")
            print(f"   Beta: {stock_data['beta']:.2f}")
            print("-"*60)
        else:
            print_log("获取数据失败", "ERROR")
    except Exception as e:
        print_log(f"获取数据失败: {str(e)}", "ERROR")
    
    print("\n" + "="*80)
    print("📊 实战演示: 投资组合风险分析")
    print("="*80)
    
    print("\n🔍 正在分析 AAPL, GOOGL, MSFT 的投资组合风险...")
    try:
        portfolio = yfinance_integrator.get_portfolio_data(["AAPL", "GOOGL", "MSFT"])
        if portfolio:
            risk_result = analyzer.evaluate_portfolio_risk(portfolio)
            print("\n✅ 风险分析结果:")
            print("-"*60)
            print(f"   📊 风险评分: {risk_result['risk_score']}/100")
            print(f"   🎯 风险等级: {risk_result['risk_level']}")
            print(f"   📈 波动率: {risk_result['volatility'] * 100:.2f}%")
            print(f"   💎 夏普比率: {risk_result['sharpe_ratio']:.2f}")
            print(f"   📉 最大回撤: {risk_result['max_drawdown'] * 100:.2f}%")
            print(f"   🎯 预期收益: {risk_result['expected_return'] * 100:.2f}%")
            print("-"*60)
            
            # 风险条形图
            print("\n   📊 风险可视化:")
            bar_length = 50
            risk_bar = "█" * int(risk_result['risk_score'] / 2)
            empty_bar = "░" * (bar_length - int(risk_result['risk_score'] / 2))
            print(f"   [{risk_bar}{empty_bar}] {risk_result['risk_score']}%")
        else:
            print_log("获取投资组合数据失败", "ERROR")
    except Exception as e:
        print_log(f"分析失败: {str(e)}", "ERROR")
    
    print("\n" + "="*80)
    print("⚡ 实战演示: 投资组合优化")
    print("="*80)
    
    print("\n🔧 正在优化 AAPL, MSFT, AMZN 的投资组合...")
    try:
        import pandas as pd
        
        portfolio = yfinance_integrator.get_portfolio_data(["AAPL", "MSFT", "AMZN"])
        
        returns_data = []
        valid_tickers = []
        
        for ticker in ["AAPL", "MSFT", "AMZN"]:
            if ticker in portfolio:
                hist = portfolio[ticker].get('history', [])
                if hist:
                    prices = [h['Close'] for h in hist if 'Close' in h]
                    if len(prices) > 1:
                        returns = pd.Series(prices).pct_change().dropna()
                        returns_data.append(returns)
                        valid_tickers.append(ticker)
        
        if returns_data:
            returns_df = pd.DataFrame(dict(zip(valid_tickers, returns_data))).dropna()
            weights, sharpe_ratio = optimizer.optimize_max_sharpe(returns_df)
            
            print("\n✅ 优化结果 (最大化夏普比率):")
            print("-"*60)
            print(f"   🎯 优化目标: 最大化夏普比率")
            print(f"   💎 夏普比率: {sharpe_ratio:.2f}")
            print(f"   📊 最优配置:")
            
            total_weight = 0
            for ticker, weight in zip(valid_tickers, weights):
                total_weight += weight
                print(f"      • {ticker}: {(weight * 100):.1f}%")
            
            print(f"   🔄 权重总和: {total_weight * 100:.1f}%")
            print("-"*60)
        else:
            print_log("无法获取足够数据进行优化", "WARNING")
    except Exception as e:
        print_log(f"优化失败: {str(e)}", "ERROR")
    
    print("\n" + "="*80)
    print("🎬 工作流程总结")
    print("="*80)
    
    summary = """
┌─────────────────────────────────────────────────────────┐
│              Agent 完整工作流程                          │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   用户提问                                               │
│       ↓                                                 │
│   ┌──────────────┐                                      │
│   │  LLM理解意图 │                                      │
│   └──────┬───────┘                                      │
│          ↓                                              │
│   ┌──────────────┐    不需要工具                         │
│   │ 需要调用工具？│─────────────────→ 直接回答用户        │
│   └──────┬───────┘                                      │
│     是   ↓                                              │
│   ┌──────────────┐                                      │
│   │ 选择合适工具 │                                      │
│   └──────┬───────┘                                      │
│          ↓                                              │
│   ┌──────────────┐                                      │
│   │ 执行工具调用 │                                      │
│   │ (获取数据)   │                                      │
│   └──────┬───────┘                                      │
│          ↓                                              │
│   ┌──────────────┐                                      │
│   │ LLM总结结果 │                                      │
│   └──────┬───────┘                                      │
│          ↓                                              │
│   返回最终回答给用户                                     │
│                                                         │
└─────────────────────────────────────────────────────────┘
    """
    print(summary)
    
    print("📋 工具列表:")
    print("  • get_stock_data      - 获取股票实时数据")
    print("  • analyze_portfolio_risk - 分析投资组合风险")
    print("  • analyze_stock       - 分析股票基本面")
    print("  • optimize_portfolio  - 优化投资组合配置")
    print("  • query_document      - 查询金融文档知识库")

if __name__ == "__main__":
    main()
