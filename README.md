# FinRAG Agent Investment System

基于RAG（检索增强生成）和智能Agent的金融投资分析系统，提供股票查询、投资组合分析、风险评估和智能问答等功能。

## 功能特性

- 🤖 **智能Agent** - 具备工具调用能力的金融投资助手
- 📚 **RAG检索** - 基于向量数据库的金融文档检索
- 📈 **实时股票数据** - 集成Yahoo Finance获取实时行情
- 📊 **投资组合分析** - 风险评估、夏普比率、最大回撤等指标
- ⚡ **组合优化** - 基于夏普比率最大化或波动率最小化的优化策略
- 🌐 **Web界面** - 现代化的可视化前端界面

## 技术栈

- **后端**: FastAPI + Python
- **前端**: HTML + JavaScript + Chart.js
- **LLM**: OpenAI GPT-4
- **向量数据库**: FAISS
- **嵌入模型**: Sentence Transformers
- **数据来源**: Yahoo Finance

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env .env
```

编辑 `.env` 文件，添加您的 OpenAI API Key：

```env
OPENAI_API_KEY=your_openai_api_key
```

### 3. 启动服务

```bash
python run.py
```

### 4. 访问界面

打开浏览器访问：http://localhost:8000

## 项目结构

```
FinRAG_Agent_Investment_System/
├── src/
│   ├── agent/              # 智能代理模块
│   │   ├── base_agent.py   # 基础Agent类
│   │   ├── tools.py        # 工具定义
│   │   └── financial_agent.py  # 金融Agent实现
│   ├── analysis/           # 分析模块
│   │   ├── financial_analyzer.py   # 金融指标分析
│   │   └── portfolio_optimizer.py  # 投资组合优化
│   ├── api/                # API模块
│   │   ├── main.py         # FastAPI主入口
│   │   ├── endpoints.py    # API端点定义
│   │   └── schemas.py      # Pydantic模型
│   ├── data/               # 数据模块
│   │   ├── document_loader.py     # 文档加载器
│   │   └── yfinance_integrator.py # Yahoo Finance集成
│   ├── rag/                # RAG模块
│   │   ├── vector_store.py # 向量存储
│   │   └── retrieval.py    # 检索逻辑
│   └── utils/              # 工具模块
│       └── logger.py       # 日志工具
├── frontend/               # 前端界面
│   └── index.html          # 主页面
├── data/                   # 数据目录
│   └── documents/          # 金融文档
├── tests/                  # 测试模块
├── requirements.txt        # 依赖列表
├── config.py               # 配置管理
├── .env.example            # 环境变量模板
└── run.py                  # 启动脚本
```

## API接口

### 股票查询
```
POST /api/stock
{
    "ticker": "AAPL",
    "period": "1y"
}
```

### 投资组合风险分析
```
POST /api/portfolio/risk
{
    "tickers": ["AAPL", "GOOGL", "MSFT"]
}
```

### 投资组合优化
```
POST /api/portfolio/optimize
{
    "tickers": ["AAPL", "GOOGL", "MSFT"],
    "objective": "max_sharpe"
}
```

### RAG文档检索
```
POST /api/rag/query
{
    "query": "2024年投资策略建议"
}
```

### 智能Agent查询
```
POST /api/agent/query
{
    "query": "分析AAPL和GOOGL的投资组合风险"
}
```

## 使用示例

### 智能助手对话
```
用户: 帮我分析一下AAPL和MSFT的投资组合风险
Agent: 正在获取股票数据...正在分析投资组合风险...
       投资组合风险分析结果：
       - 风险评分：65/100
       - 风险等级：中等
       - 波动率：18.5%
       - 夏普比率：1.25
```

### 组合优化
```
输入: AAPL, GOOGL, MSFT, AMZN
优化目标: 最大化夏普比率

结果:
- AAPL: 30%
- GOOGL: 25%
- MSFT: 35%
- AMZN: 10%
夏普比率: 1.85
```

## 测试

运行测试：

```bash
python -m pytest tests/
```

## 许可证

MIT License
