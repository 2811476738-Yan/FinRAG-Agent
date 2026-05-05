#!/usr/bin/env python3
"""
FinRAG Agent 主运行脚本
本地大模型 + 本地Embedding + 本地FAISS向量库
"""

import os
os.environ['HF_HUB_ENABLE_SYMLINKS'] = '0'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retrieval import RAGRetrieval
from src.agent.financial_agent import FinancialAgent, AgentExecutor
from src.agent.tools import (
    StockDataTool,
    PortfolioRiskTool,
    StockAnalysisTool,
    PortfolioOptimizationTool,
    RAGQueryTool
)
from src.data.yfinance_integrator import YahooFinanceIntegrator
from src.analysis.financial_analyzer import FinancialAnalyzer
from src.analysis.portfolio_optimizer import PortfolioOptimizer
from config import settings

def initialize_system():
    """初始化系统组件"""
    print("=" * 60)
    print("FinRAG Agent 投资分析系统 - 本地模型版本")
    print("=" * 60)
    print("\n[1/5] 初始化数据接口...")
    yfinance_integrator = YahooFinanceIntegrator()
    print("      数据接口初始化完成")

    print("\n[2/5] 初始化分析器...")
    analyzer = FinancialAnalyzer()
    optimizer = PortfolioOptimizer()
    print("      分析器初始化完成")

    print("\n[3/5] 初始化本地向量数据库...")
    rag_retrieval = RAGRetrieval()
    stats = rag_retrieval.get_stats()
    vector_stats = stats.get('vector_store', {})
    print(f"      向量库已加载: {vector_stats.get('total_documents', 0)} 个文档")
    print(f"      Embedding模型: {vector_stats.get('model_name', 'unknown')}")

    print("\n[4/5] 初始化Agent工具...")
    tools = [
        StockDataTool(yfinance_integrator),
        PortfolioRiskTool(yfinance_integrator, analyzer),
        StockAnalysisTool(yfinance_integrator, analyzer),
        PortfolioOptimizationTool(yfinance_integrator, optimizer),
        RAGQueryTool(rag_retrieval)
    ]
    print(f"      已加载 {len(tools)} 个工具")

    print("\n[5/5] 初始化本地LLM...")
    financial_agent = FinancialAgent(tools=tools)
    agent_executor = AgentExecutor(financial_agent)
    print("      本地LLM初始化完成")

    print("\n" + "=" * 60)
    print("系统初始化完成！所有组件已就绪。")
    print("=" * 60)
    if os.environ.get("FINRAG_SKIP_YAHOO", "").strip().lower() in ("1", "true", "yes", "on"):
        print("      提示: FINRAG_SKIP_YAHOO 已开启，行情使用内置演示数据。", flush=True)
    else:
        yto = os.environ.get("FINRAG_YFINANCE_TIMEOUT", "15")
        ywall = os.environ.get("FINRAG_YFINANCE_WALL_SEC", "20")
        print(
            f"      提示: Yahoo 单次 HTTP 超时 {yto}s、整段请求最多约 {ywall}s，仍失败则用演示数据；"
            "无法访问外网可设 FINRAG_SKIP_YAHOO=1",
            flush=True,
        )

    return {
        'yfinance_integrator': yfinance_integrator,
        'analyzer': analyzer,
        'optimizer': optimizer,
        'rag_retrieval': rag_retrieval,
        'financial_agent': financial_agent,
        'agent_executor': agent_executor,
        'tools': tools
    }

def interactive_mode(components):
    """交互模式"""
    agent_executor = components['agent_executor']
    rag_retrieval = components['rag_retrieval']

    print("\n" + "=" * 60)
    print("交互模式 - 输入您的问题，输入 'quit' 退出")
    print("=" * 60)

    while True:
        try:
            sys.stdout.write("\n>>> ")
            sys.stdout.flush()
            query = input().strip()
            if query.lower() in ['quit', 'exit', 'q']:
                print("感谢使用，再见！")
                break
            if not query:
                continue

            print(
                "\n正在处理您的请求…（Yahoo 全程最多约 "
                f"{os.environ.get('FINRAG_YFINANCE_WALL_SEC', '20')} "
                "秒，超时则用演示数据；环境变量 FINRAG_SKIP_YAHOO=1 可跳过外网）",
                flush=True,
            )
            result = agent_executor.execute(query)

            print("\n" + "-" * 40, flush=True)
            print("回答:", flush=True)
            print("-" * 40, flush=True)
            print(result.get('answer', '无法生成回答'), flush=True)

            if result.get('tool_results'):
                print("\n使用的工具:", flush=True)
                for tc in result['tool_results']:
                    print(f"  - {tc['tool']}", flush=True)

            print("-" * 40, flush=True)
            print("\n（已完成）可继续输入问题，或输入 quit 退出。\n", flush=True)

        except KeyboardInterrupt:
            print("\n\n感谢使用，再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")

def demo_mode(components):
    """演示模式"""
    agent_executor = components['agent_executor']
    rag_retrieval = components['rag_retrieval']

    print("\n" + "=" * 60)
    print("演示模式 - 运行示例查询")
    print("=" * 60)

    demo_queries = [
        "请分析一下苹果公司的财务状况",
        "解释一下什么是夏普比率",
        "给我推荐一个科技股的投资组合",
        "如何进行风险管理工作",
    ]

    for i, query in enumerate(demo_queries, 1):
        print(f"\n{'=' * 40}")
        print(f"演示 {i}: {query}")
        print('=' * 40)

        try:
            result = agent_executor.execute(query)
            print("\n回答:")
            print(result.get('answer', '无法生成回答'))

            if result.get('tool_results'):
                print("\n使用的工具:")
                for tc in result['tool_results']:
                    print(f"  - {tc['tool']}")

        except Exception as e:
            print(f"错误: {e}")

        print()

def main():
    import argparse

    parser = argparse.ArgumentParser(description='FinRAG Agent 投资分析系统')
    parser.add_argument('--mode', choices=['interactive', 'demo', 'api'],
                        default='interactive',
                        help='运行模式')
    parser.add_argument('--port', type=int, default=8000,
                        help='API服务端口')
    args = parser.parse_args()

    components = initialize_system()

    if args.mode == 'interactive':
        interactive_mode(components)
    elif args.mode == 'demo':
        demo_mode(components)
    elif args.mode == 'api':
        print(f"\n启动API服务在端口 {args.port}...")
        from src.api.main import app
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=args.port)

if __name__ == "__main__":
    main()
