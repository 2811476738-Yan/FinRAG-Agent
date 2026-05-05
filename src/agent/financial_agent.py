"""
本地金融Agent模块
使用本地LLM模型进行对话和工具调用
保留原有的Agent工具调用逻辑不变
"""

import json
from typing import Dict, Any, List, Optional

from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from src.agent.base_agent import Agent, Tool
from src.utils.logger import get_logger
from config import LLM_MODEL_PATH
from config.local_config import LLM_GENERATION_CONFIG

logger = get_logger(__name__)

_RISK_LEVEL_ZH = {
    "Low": "低",
    "Low-Medium": "中低",
    "Medium": "中等",
    "Medium-High": "中高",
    "High": "高",
}


def _fmt_num(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    try:
        if isinstance(v, float) and (v != v):  # NaN
            return "—"
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_market_cap(v: Any) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
        if x >= 1e12:
            return f"{x / 1e12:.2f} 万亿美元"
        if x >= 1e8:
            return f"{x / 1e8:.2f} 亿美元"
        return _fmt_num(x)
    except (TypeError, ValueError):
        return str(v)


def _is_fallback_stock_data(stock_data: Dict[str, Any]) -> bool:
    info = stock_data.get("info")
    if isinstance(info, dict) and "Fallback" in str(info.get("note", "")):
        return True
    return False


def format_tool_answer(tool_name: str, result: Any) -> str:
    """将工具原始结果格式化为面向用户的中文说明（避免直接打印 Python dict）。"""
    if isinstance(result, dict) and "error" in result:
        return f"无法完成请求：{result.get('error')}"

    if tool_name == "analyze_stock" and isinstance(result, dict):
        sd = result.get("stock_data") or {}
        an = result.get("analysis") or {}
        lines = [
            "### 基本面与估值概览",
            f"- **股票代码**：{sd.get('ticker', '—')}",
            f"- **参考价格**：{_fmt_num(sd.get('price'))}（演示/行情数据源见下说明）",
            f"- **市值**：{_fmt_market_cap(sd.get('market_cap'))}",
            f"- **市盈率 (PE)**：{_fmt_num(sd.get('pe_ratio'))}",
            f"- **市净率 (PB)**：{_fmt_num(sd.get('pb_ratio'))}",
            (
                f"- **股息率**：{_fmt_num(float(sd.get('dividend_yield')) * 100, 2)}%"
                if sd.get("dividend_yield") is not None
                else "- **股息率**：—"
            ),
            f"- **Beta**：{_fmt_num(sd.get('beta'))}",
        ]
        pc = sd.get("price_change") or {}
        if isinstance(pc, dict) and pc:
            lines.append(
                f"- **涨跌幅（参考）**：日 {_fmt_num(pc.get('daily'))}% / "
                f"周 {_fmt_num(pc.get('weekly'))}% / 月 {_fmt_num(pc.get('monthly'))}%"
            )
        lines.append("")
        lines.append("### 指标解读")
        if an.get("pe_analysis"):
            lines.append(f"- **市盈率**：{an['pe_analysis']}")
        if an.get("pb_analysis"):
            lines.append(f"- **市净率**：{an['pb_analysis']}")
        if an.get("dividend_analysis"):
            lines.append(f"- **股息**：{an['dividend_analysis']}")
        if an.get("beta_analysis"):
            lines.append(f"- **波动与风险**：{an['beta_analysis']}")
        if _is_fallback_stock_data(sd):
            lines.append("")
            lines.append(
                "> **说明**：当前未能从 Yahoo Finance 获取实时数据，以上为项目内置**演示数据**，"
                "仅用于功能演示，**不能作为投资决策依据**。若需真实行情，请检查网络/代理或设置系统代理后重试。"
            )
        return "\n".join(lines)

    if tool_name == "get_stock_data" and isinstance(result, dict):
        lines = [
            "### 股票行情与基本面（摘要）",
            f"- **代码**：{result.get('ticker', '—')}",
            f"- **价格**：{_fmt_num(result.get('price'))}",
            f"- **市值**：{_fmt_market_cap(result.get('market_cap'))}",
            f"- **PE / PB**：{_fmt_num(result.get('pe_ratio'))} / {_fmt_num(result.get('pb_ratio'))}",
        ]
        if _is_fallback_stock_data(result):
            lines.append("")
            lines.append(
                "> **说明**：当前为**演示数据**（外网行情不可用），非实时行情。"
            )
        return "\n".join(lines)

    if tool_name == "analyze_portfolio_risk" and isinstance(result, dict):
        rl = result.get("risk_level", "—")
        rl_zh = _RISK_LEVEL_ZH.get(str(rl), str(rl))
        return "\n".join(
            [
                "### 组合风险评估（摘要）",
                f"- **风险得分**：{result.get('risk_score', '—')}（越高表示综合风险越大，为模型粗算）",
                f"- **风险等级**：{rl_zh}",
                f"- **年化波动率**：{_fmt_num(result.get('volatility'))}",
                f"- **夏普比率（参考）**：{_fmt_num(result.get('sharpe_ratio'))}",
                f"- **最大回撤（参考）**：{_fmt_num(result.get('max_drawdown'))}",
                f"- **预期年化收益（参考）**：{_fmt_num(result.get('expected_return'))}",
            ]
        )

    if tool_name == "optimize_portfolio" and isinstance(result, dict):
        alloc = result.get("allocation") or {}
        parts = [
            "### 组合优化（参考权重）",
            f"- **目标**：{result.get('objective', '—')}",
        ]
        if isinstance(alloc, dict) and alloc:
            parts.append("- **建议权重**：")
            for k, w in sorted(alloc.items(), key=lambda x: -float(x[1] or 0)):
                parts.append(f"  - {k}：{_fmt_num(float(w) * 100, 2)}%")
        if result.get("sharpe_ratio") is not None:
            parts.append(f"- **夏普比率（参考）**：{_fmt_num(result.get('sharpe_ratio'))}")
        if result.get("volatility") is not None:
            parts.append(f"- **波动率（参考）**：{_fmt_num(result.get('volatility'))}")
        return "\n".join(parts)

    if tool_name == "query_document" and isinstance(result, dict):
        ans = result.get("answer", "")
        n = result.get("num_sources")
        if n is None:
            n = len(result.get("sources") or [])
        return f"{ans}\n\n*（知识库参考条数：{n}）*"

    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False, indent=2)

    return str(result)


def _tool_response(tool_name: str, result: Any) -> Dict[str, Any]:
    return {
        "answer": format_tool_answer(tool_name, result),
        "type": "tool_based",
        "tool_results": [{"tool": tool_name, "result": result}],
    }

class LocalLLMWrapper:
    """
    本地LLM包装器
    支持GPT4All和其他本地模型
    """

    def __init__(self, model_name: str = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """
        加载本地LLM模型
        """
        try:
            from gpt4all import GPT4All
            logger.info(f"Loading local LLM: {self.model_name}")
            self.model = GPT4All(
                model_name=self.model_name,
                model_path=str(LLM_MODEL_PATH),
                allow_download=False,
            )
            logger.info("Local LLM loaded successfully")
        except ImportError:
            logger.warning("gpt4all not installed")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load local LLM: {e}")
            self.model = None

    def __call__(self, messages: List) -> str:
        """
        调用本地LLM生成回复
        """
        if self.model is None:
            return "本地LLM模型未加载。请确保已运行模型下载脚本。"

        try:
            prompt = self._format_messages(messages)
            response = self.model.generate(prompt, max_tokens=512, temp=0.3, repeat_penalty=1.2)
            return response.strip()
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return f"生成回答时出错: {str(e)}"

    def _format_messages(self, messages: List) -> str:
        """
        将消息列表格式化为提示字符串
        """
        formatted = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted.append(f"系统: {msg.content}")
            elif isinstance(msg, HumanMessage):
                formatted.append(f"用户: {msg.content}")
            elif isinstance(msg, AIMessage):
                formatted.append(f"助手: {msg.content}")
        return "\n\n".join(formatted)

class FinancialAgent(Agent):
    """
    本地金融Agent
    继承原有的Agent工具调用逻辑，替换为本地LLM
    """

    def __init__(self, tools: List[Tool], model_name: str = "tinyllama-1.1b-chat-v1.0.Q4_0.gguf"):
        super().__init__(tools)
        self.llm = LocalLLMWrapper(model_name)
        self._init_prompt()

    def _init_prompt(self):
        """
        初始化Agent提示
        """
        system_prompt = """你是一个专业的金融投资顾问AI助手。

可用工具：
{tools}

规则：
- 如果用户问股票数据，使用 get_stock_data 工具
- 如果用户问投资组合风险，使用 analyze_portfolio_risk 工具
- 如果用户问股票分析，使用 analyze_stock 工具
- 如果用户问投资组合优化，使用 optimize_portfolio 工具
- 如果用户问金融知识，使用 query_document 工具

格式：如果需要调用工具，输出：TOOL:工具名|参数
否则直接用中文回答用户问题。

用户: """

        self.system_message = SystemMessage(content=system_prompt)

    def run(self, query: str) -> Dict[str, Any]:
        """
        执行用户查询
        """
        self.conversation_history.append(HumanMessage(content=query))
        query_lower = query.lower()

        if any(k in query_lower for k in ['苹果', 'apple', 'aapl', '财务状况', '财务分析', '基本面']):
            tool = self.get_tool('analyze_stock')
            if tool:
                result = tool.execute(ticker='AAPL')
                return _tool_response('analyze_stock', result)

        if any(k in query_lower for k in ['股票数据', '股价', 'stock', '行情']):
            tool = self.get_tool('get_stock_data')
            ticker = 'AAPL'
            if '苹果' in query_lower or 'apple' in query_lower:
                ticker = 'AAPL'
            elif '谷歌' in query_lower or 'google' in query_lower:
                ticker = 'GOOGL'
            elif '微软' in query_lower or 'microsoft' in query_lower:
                ticker = 'MSFT'
            elif '特斯拉' in query_lower or 'tesla' in query_lower:
                ticker = 'TSLA'
            elif '英伟达' in query_lower or 'nvidia' in query_lower:
                ticker = 'NVDA'
            if tool:
                result = tool.execute(ticker=ticker, period='1y')
                return _tool_response('get_stock_data', result)

        if any(k in query_lower for k in ['风险', 'risk', '风险评估']):
            tool = self.get_tool('analyze_portfolio_risk')
            if tool:
                result = tool.execute(tickers=['AAPL', 'MSFT', 'GOOGL'])
                return _tool_response('analyze_portfolio_risk', result)

        if any(k in query_lower for k in ['优化', '组合', 'portfolio', '投资组合']):
            tool = self.get_tool('optimize_portfolio')
            if tool:
                result = tool.execute(tickers=['AAPL', 'MSFT', 'GOOGL', 'NVDA'], objective='max_sharpe')
                return _tool_response('optimize_portfolio', result)

        if any(k in query_lower for k in ['文档', '知识', 'query_document', '查询']):
            tool = self.get_tool('query_document')
            if tool:
                result = tool.execute(query=query)
                return _tool_response('query_document', result)

        tool = self.get_tool('query_document')
        if tool:
            result = tool.execute(query=query)
            return _tool_response('query_document', result)

        response = "抱歉，我没有理解您的问题。请尝试询问股票分析、投资组合优化、风险评估或金融知识相关问题。"
        return {'answer': response, 'type': 'direct'}

    def _parse_function_calls(self, content: str) -> Optional[List[Dict[str, Any]]]:
        """
        解析LLM返回的函数调用
        """
        if 'TOOL:' not in content:
            return None

        try:
            import re
            match = re.search(r'TOOL:(\w+)\|(.+)', content)
            if match:
                tool_name = match.group(1)
                params_str = match.group(2).strip()

                parameters = {}
                if 'ticker' in params_str.lower():
                    ticker_match = re.search(r'[tT]icker[iI]d["\s:=]+([A-Z]+)', params_str)
                    if ticker_match:
                        parameters['ticker'] = ticker_match.group(1)

                if 'tickers' in params_str.lower():
                    tickers_match = re.search(r'\[([A-Z,\s]+)\]', params_str)
                    if tickers_match:
                        parameters['tickers'] = [t.strip() for t in tickers_match.group(1).split(',')]

                if 'query' in params_str.lower():
                    query_match = re.search(r'["\']([^"\']+)["\']', params_str)
                    if query_match:
                        parameters['query'] = query_match.group(1)

                return [{"name": tool_name, "parameters": parameters}]
        except Exception as e:
            logger.error(f"Failed to parse function calls: {e}")

        return None

    def _execute_tool_calls(self, function_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        执行工具调用
        """
        results = []

        for call in function_calls:
            tool_name = call.get('name')
            parameters = call.get('parameters', {})

            tool = self.get_tool(tool_name)
            if not tool:
                results.append({'error': f"工具 {tool_name} 不存在"})
                continue

            try:
                result = tool.execute(**parameters)
                results.append({
                    'tool': tool_name,
                    'parameters': parameters,
                    'result': result
                })
            except Exception as e:
                logger.error(f"Tool execution error: {e}")
                results.append({'error': f"工具 {tool_name} 执行失败: {str(e)}"})

        final_response = self._summarize_results(results, function_calls)

        return {
            'answer': final_response,
            'type': 'tool_based',
            'tool_results': results
        }

    def _summarize_results(self, results: List[Dict[str, Any]], function_calls: List[Dict[str, Any]]) -> str:
        """
        使用LLM总结工具执行结果
        """
        results_str = "\n\n".join([str(r) for r in results])

        summary_prompt = f"""
根据以下工具执行结果，用自然语言用中文总结并回答用户的问题：

工具执行结果：
{results_str}

请提供清晰、专业的总结报告，用中文回答。
"""

        messages = [
            SystemMessage(content="你是专业的金融分析助手，请用中文提供详细的总结报告"),
            HumanMessage(content=summary_prompt)
        ]

        response = self.llm(messages)
        return response

class AgentExecutor:
    """
    Agent执行器
    负责执行用户查询并返回结果
    """

    def __init__(self, agent: Agent):
        self.agent = agent

    def execute(self, query: str) -> Dict[str, Any]:
        """
        执行查询
        """
        try:
            result = self.agent.run(query)
            return result
        except Exception as e:
            logger.error(f"Agent execution error: {e}")
            return {'answer': f"执行出错: {str(e)}", 'type': 'error'}
