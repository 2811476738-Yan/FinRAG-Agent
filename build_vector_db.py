#!/usr/bin/env python3
"""
向量数据库构建脚本
将 data/documents/ 目录下的所有文档分块、向量化，并存储到本地FAISS向量库

使用方法:
    python build_vector_db.py

输出:
    - data/faiss_index/index.faiss: FAISS向量索引
    - data/faiss_index/doc_store.pkl: 文档存储
"""

import os
import sys
from pathlib import Path
import json
import re
from typing import List, Dict, Any

PROJECT_ROOT = Path(__file__).parent
DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents"
INDEX_PATH = PROJECT_ROOT / "data" / "faiss_index"

sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.vector_store import VectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DocumentLoader:
    """
    文档加载器
    支持多种格式的金融文档
    """

    def __init__(self, documents_path: Path):
        self.documents_path = documents_path
        self.supported_extensions = ['.txt', '.csv', '.json', '.html', '.md']

    def load_all_documents(self) -> List[Dict[str, Any]]:
        """
        加载所有支持的文档
        """
        documents = []

        if not self.documents_path.exists():
            logger.warning(f"Documents path does not exist: {self.documents_path}")
            return documents

        logger.info(f"Loading documents from: {self.documents_path}")

        for file_path in self.documents_path.rglob('*'):
            if file_path.suffix.lower() in self.supported_extensions:
                try:
                    doc = self._load_file(file_path)
                    if doc and doc.get('content'):
                        documents.append(doc)
                        logger.info(f"Loaded: {file_path.name} ({len(doc['content'])} chars)")
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

    def _load_file(self, file_path: Path) -> Dict[str, Any]:
        """
        加载单个文件
        """
        ext = file_path.suffix.lower()

        if ext == '.txt':
            return self._load_txt(file_path)
        elif ext == '.csv':
            return self._load_csv(file_path)
        elif ext == '.json':
            return self._load_json(file_path)
        elif ext == '.html':
            return self._load_html(file_path)
        elif ext == '.md':
            return self._load_txt(file_path)

        return None

    def _load_txt(self, file_path: Path) -> Dict[str, Any]:
        """加载文本文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return {
                'source': str(file_path),
                'content': content,
                'type': 'text',
                'title': file_path.stem
            }
        except Exception as e:
            logger.error(f"Error loading txt {file_path}: {e}")
            return None

    def _load_csv(self, file_path: Path) -> Dict[str, Any]:
        """加载CSV文件"""
        try:
            import pandas as pd
            df = pd.read_csv(file_path)
            content = df.to_string()
            return {
                'source': str(file_path),
                'content': content,
                'type': 'csv',
                'title': file_path.stem,
                'dataframe': df.to_dict('records')
            }
        except Exception as e:
            logger.error(f"Error loading csv {file_path}: {e}")
            return None

    def _load_json(self, file_path: Path) -> Dict[str, Any]:
        """加载JSON文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if isinstance(data, str):
                content = data
            elif isinstance(data, dict):
                content = json.dumps(data, indent=2, ensure_ascii=False)
            elif isinstance(data, list):
                content = json.dumps(data, indent=2, ensure_ascii=False)
            else:
                content = str(data)

            return {
                'source': str(file_path),
                'content': content,
                'type': 'json',
                'title': file_path.stem,
                'data': data
            }
        except Exception as e:
            logger.error(f"Error loading json {file_path}: {e}")
            return None

    def _load_html(self, file_path: Path) -> Dict[str, Any]:
        """加载HTML文件"""
        try:
            from bs4 import BeautifulSoup
            with open(file_path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')
            content = soup.get_text(separator='\n', strip=True)
            return {
                'source': str(file_path),
                'content': content,
                'type': 'html',
                'title': soup.title.string if soup.title else file_path.stem
            }
        except Exception as e:
            logger.error(f"Error loading html {file_path}: {e}")
            return None

class FinancialDocumentProcessor:
    """
    金融文档处理器
    对金融文档进行预处理和解析
    """

    def __init__(self):
        self.price_pattern = re.compile(r'¥?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)')
        self.date_pattern = re.compile(r'(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})')
        self.percent_pattern = re.compile(r'([+-]?\d+(?:\.\d+)?)%')
        self.ticker_pattern = re.compile(r'\b[A-Z]{2,5}\b')

    def extract_key_metrics(self, content: str) -> Dict[str, Any]:
        """
        从文档内容中提取关键金融指标
        """
        metrics = {}

        patterns = {
            'pe_ratio': (r'市盈率[：:]\s*([\d.]+)', float),
            'pb_ratio': (r'市净率[：:]\s*([\d.]+)', float),
            'roe': (r'净资产收益率[：:]\s*([\d.]+)%?', lambda x: float(x) / 100 if '%' in x else float(x)),
            'revenue': (r'营业收入[：:]\s*([\d.,]+)', lambda x: float(x.replace(',', ''))),
            'net_profit': (r'净利润[：:]\s*([\d.,]+)', lambda x: float(x.replace(',', ''))),
            'market_cap': (r'市值[：:]\s*([\d.,]+)', lambda x: float(x.replace(',', ''))),
        }

        for key, (pattern, converter) in patterns.items():
            match = re.search(pattern, content)
            if match:
                try:
                    metrics[key] = converter(match.group(1))
                except:
                    pass

        return metrics

    def clean_content(self, content: str) -> str:
        """
        清理文档内容
        """
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = re.sub(r' {2,}', ' ', content)
        content = re.sub(r'\t+', ' ', content)
        content = content.strip()

        return content

class VectorDBBuilder:
    """
    向量数据库构建器
    负责构建本地FAISS向量库
    """

    def __init__(self):
        self.doc_loader = DocumentLoader(DOCUMENTS_PATH)
        self.doc_processor = FinancialDocumentProcessor()
        self.vector_store = None

    def build(self, rebuild: bool = False):
        """
        构建向量数据库

        Args:
            rebuild: 是否重建索引（清空后重建）
        """
        logger.info("=" * 60)
        logger.info("[START] Building vector database")
        logger.info("=" * 60)

        INDEX_PATH.mkdir(parents=True, exist_ok=True)

        self.vector_store = VectorStore(str(INDEX_PATH))

        if rebuild:
            logger.info("Rebuild mode: clearing existing index")
            self.vector_store.clear()

        logger.info(f"Loading documents from: {DOCUMENTS_PATH}")
        documents = self.doc_loader.load_all_documents()

        if not documents:
            logger.warning("No documents found! Please add documents to data/documents/")
            self._generate_sample_documents()
            documents = self.doc_loader.load_all_documents()

        processed_docs = []
        for doc in documents:
            processed_doc = self._process_document(doc)
            if processed_doc:
                processed_docs.append(processed_doc)

        if processed_docs:
            logger.info(f"Adding {len(processed_docs)} documents to vector store")
            self.vector_store.add_documents(processed_docs)
        else:
            logger.warning("No processed documents to add")

        stats = self.vector_store.get_index_stats()
        logger.info("=" * 60)
        logger.info("[OK] Vector database build complete!")
        logger.info("=" * 60)
        logger.info(f"Statistics:")
        logger.info(f"  - Total documents: {stats['total_documents']}")
        logger.info(f"  - Vector dimension: {stats['dimension']}")
        logger.info(f"  - Embedding model: {stats['model_name']}")
        logger.info(f"  - Index path: {INDEX_PATH}")

        return stats

    def _process_document(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理单个文档
        """
        content = doc.get('content', '')

        content = self.doc_processor.clean_content(content)

        metrics = self.doc_processor.extract_key_metrics(content)

        processed_doc = {
            'content': content,
            'source': doc.get('source', ''),
            'title': doc.get('title', 'Untitled'),
            'type': doc.get('type', 'unknown'),
        }

        if metrics:
            processed_doc['extracted_metrics'] = metrics

        return processed_doc

    def _generate_sample_documents(self):
        """
        生成示例金融文档
        当data/documents为空时自动调用
        """
        logger.info("Generating sample financial documents...")

        sample_docs = [
            {
                'filename': 'apple_annual_report_2023.txt',
                'content': '''
Apple Inc. 2023年度财务报告

一、公司概况
Apple Inc.是一家美国跨国科技公司，总部位于加利福尼亚州库比蒂诺。
公司主要从事设计、开发、销售消费电子产品、软件和在线服务。

二、财务指标
- 市盈率(PE): 28.5
- 市净率(PB): 45.2
- 净资产收益率(ROE): 17.5%
- 毛利率: 44.3%

三、营收构成
- iPhone业务: 2006亿美元
- Mac业务: 293亿美元
- iPad业务: 193亿美元
- 可穿戴设备: 412亿美元
- 服务业务: 794亿美元

四、关键数据
- 营业收入: 3943亿美元
- 净利润: 998亿美元
- 研发费用: 285亿美元
- 员工总数: 164000人

五、2024年展望
公司预计将继续保持稳健增长，重点关注:
1. 服务业务持续增长
2. AR/VR产品线扩展
3. 人工智能技术整合
'''
            },
            {
                'filename': 'microsoft_annual_report_2023.txt',
                'content': '''
Microsoft Corporation 2023年度财务报告

一、公司概况
Microsoft Corporation是一家全球领先的科技公司，
主要从事软件开发、云计算服务和消费电子产品。

二、财务指标
- 市盈率(PE): 35.2
- 市净率(PB): 12.8
- 净资产收益率(ROE): 38.5%
- 毛利率: 68.5%

三、营收构成
- 智能云业务: 879亿美元
- 生产力和业务流程: 596亿美元
- 更多个人计算: 596亿美元

四、关键数据
- 营业收入: 2075亿美元
- 净利润: 724亿美元
- 研发费用: 272亿美元
- 市值: 2.8万亿美元

五、战略重点
1. Azure云计算平台扩张
2. AI技术深度整合
3. 企业服务解决方案
4. 游戏业务增长
'''
            },
            {
                'filename': 'alibaba_annual_report_2023.txt',
                'content': '''
Alibaba Group 2024财年财务报告

一、公司概况
阿里巴巴集团是全球领先的电子商务和云计算公司，
业务涵盖零售、批发贸易、云计算、数字媒体等。

二、财务指标
- 市盈率(PE): 12.5
- 市净率(PB): 1.8
- 净资产收益率(ROE): 8.2%
- 毛利率: 38.5%

三、营收构成
- 淘宝天猫: 3164亿元人民币
- 云计算: 772亿元人民币
- 菜鸟物流: 245亿元人民币
- 数字媒体: 320亿元人民币

四、关键数据
- 营业收入: 8687亿元人民币
- 净利润: 800亿元人民币
- 活跃买家: 9.03亿
- 员工总数: 235000人

五、发展战略
1. 全球化扩张
2. 云计算技术投入
3. 人工智能应用
4. 乡村振兴支持
'''
            },
            {
                'filename': 'investment_strategy_2024.txt',
                'content': '''
2024年度投资策略报告

一、宏观经济展望

2024年全球经济展望：
- 全球GDP增速预计为2.8%
- 美联储可能开始降息周期
- 中国经济温和复苏，GDP增速约5%
- 通胀压力逐步缓解

二、股票市场策略

1. 美股市场
- 标配为主，关注科技和医疗
- 看好AI相关产业链
- 警惕利率敏感型行业

2. A股市场
- 超配，受益于政策支持
- 重点关注：新能源、半导体、人工智能
- 回避房地产相关板块

三、行业配置建议

推荐行业（超配）：
- 人工智能产业链
- 新能源汽车及配套
- 半导体国产替代
- 创新药物研发

标配行业：
- 消费电子
- 银行保险
- 基础设施建设

低配行业：
- 房地产
- 传统能源
- 高负债企业

四、风险提示

1. 地缘政治风险
2. 美联储货币政策变化
3. 中美贸易关系
4. 房地产市场波动

五、资产配置建议

建议配置比例：
- 股票: 60-70%
- 债券: 20-25%
- 现金: 5-10%
- 商品: 5%

风险等级：中等
预期年化收益：8-12%
最大回撤控制：15-20%
'''
            },
            {
                'filename': 'portfolio_risk_management.txt',
                'content': '''
投资组合风险管理手册

一、风险管理框架

1. 风险识别
- 市场风险
- 信用风险
- 流动性风险
- 操作风险

2. 风险评估
- VaR (Value at Risk) 模型
- 历史模拟法
- 蒙特卡洛模拟

3. 风险控制
- 分散化投资
- 止损机制
- 对冲策略

二、风险指标体系

1. 波动率
- 历史波动率
- 隐含波动率
- 实际波动率

2. 相关性
- 资产间相关性
- 行业相关性
- 地区相关性

3. 风险收益指标
- 夏普比率 (Sharpe Ratio)
- 索提诺比率 (Sortino Ratio)
- 最大回撤 (Max Drawdown)
- 卡玛比率 (Calmar Ratio)

三、组合优化方法

1. 均值-方差模型
- 目标：最大化收益，最小化风险
- 约束：权重之和为1

2. 风险平价模型
- 目标：各资产风险贡献相等
- 优势：更加分散化

3. Black-Litterman模型
- 结合市场均衡与投资者观点
- 更合理的预期收益

四、压力测试

场景1：股市暴跌30%
场景2：利率上升200bp
场景3：信用利差扩大
场景4：流动性枯竭

五、监控与报告

日报告：
- 组合盈亏
- 风险指标
- 仓位变动

周报告：
- 归因分析
- 风险评估
- 调整建议

月报告：
- 绩效评估
- 风险总结
- 策略回顾
'''
            },
            {
                'filename': 'stock_analysis_technology.txt',
                'content': '''
科技行业股票分析方法论

一、行业特点

1. 高成长性
- 收入增速通常高于传统行业
- 技术迭代快，持续研发投入

2. 高波动性
- 估值波动大
- 受益于市场情绪

3. 赢家通吃
- 市场份额集中
- 强者恒强

二、财务分析

1. 盈利能力
- 毛利率：科技公司通常 > 40%
- 净利率：优秀公司 > 20%
- ROE：持续 > 15% 为优质

2. 成长能力
- 收入增速： > 20% 为高增长
- 利润增速：与收入增速匹配
- 研发占比： > 10% 为创新型

3. 现金流
- 经营现金流应为正
- 自由现金流充裕
- 避免重资产模式

三、估值方法

1. PE估值
- 适用：成熟期公司
- 注意：高PE可能高增长预期

2. PS估值
- 适用：亏损或低利润公司
- 电商、软件即服务(SaaS)

3. DCF估值
- 适用：长期投资者
- 参数：永续增长率、WACC

四、关键指标

1. 用户指标
- MAU/DAU：用户活跃度
- 付费转化率
- 用户留存率
- LTV：用户生命周期价值

2. 运营指标
- GMV：商品交易总额
- 订阅率
- 客户获取成本(CAC)
- 客户生命周期价值(CLV)

3. 技术指标
- 研发投入占比
- 专利数量
- 技术人才占比

五、风险因素

1. 技术替代风险
2. 监管政策风险
3. 人才流失风险
4. 竞争加剧风险
5. 知识产权风险
'''
            },
            {
                'filename': 'bond_analysis_guide.txt',
                'content': '''
债券投资分析指南

一、债券基础

1. 债券定义
债券是发行者为筹集资金发行的、约定在一定期限还本付息的有价证券。

2. 债券要素
- 面值：100元
- 票面利率：固定或浮动
- 期限：1-30年
- 到期日：偿还本金日期

二、债券分类

1. 按发行主体
- 国债：国家信用，零风险
- 金融债：银行等金融机构
- 企业债：公司信用
- 城投债：地方政府融资平台

2. 按票息
- 固定利率债
- 浮动利率债
- 零息债

3. 按期限
- 短期债券：<1年
- 中期债券：1-10年
- 长期债券：>10年

三、收益率分析

1. 到期收益率(YTM)
- 假设持有至到期
- 考虑再投资

2. 即期利率
- 不同期限的即期利率
- 构建收益率曲线

3. 持有期收益率
- 非持有到期的收益率
- 考虑买卖价格

四、风险分析

1. 利率风险
- 价格与利率反向变动
- 久期衡量敏感度

2. 信用风险
- 违约概率
- 回收率

3. 流动性风险
- 买卖价差
- 变现能力

4. 再投资风险
- 利息再投资回报
- 利率下降时风险

五、投资策略

1. 久期策略
- 牛市：拉长久期
- 熊市：缩短久期

2. 信用策略
- 信用下沉：追求高收益
- 信用升级：降低风险

3. 期限结构策略
- 梯形策略：均匀分布
- 子弹策略：集中某期限
- 哑铃策略：短长期搭配
'''
            },
            {
                'filename': 'options_trading_basics.txt',
                'content': '''
期权交易入门指南

一、期权基础

1. 期权定义
期权是一种合约，赋予持有者在特定日期或之前以固定价格买入或卖出资产的权利。

2. 基本类型
- 看涨期权(Call)：买入权利
- 看跌期权(Put)：卖出权利

3. 期权要素
- 标的资产
- 行权价格
- 到期日
- 权利金

二、期权价格

1. 内在价值
- Call：max(S-K, 0)
- Put：max(K-S, 0)

2. 时间价值
- 距离到期时间越长，价值越高
- 波动率越高，时间价值越大

3. 影响因子
- 标的资产价格
- 行权价格
- 剩余期限
- 波动率
- 无风险利率

三、希腊字母

1. Delta
- 标的资产价格变化对期权价格的影响
- Call Delta: 0~1
- Put Delta: -1~0

2. Gamma
- Delta变化率
- 越是价平，Gamma越大

3. Theta
- 时间衰减
- 每天损失的时间价值

4. Vega
- 波动率变化影响
- 波动率上升，期权价格上涨

四、基本策略

1. 买入看涨期权
- 预期上涨
- 最大损失：权利金
- 最大收益：无限

2. 买入看跌期权
- 预期下跌
- 最大损失：权利金
- 最大收益：K-权利金

3. 备兑看涨
- 持有标的+卖出Call
- 增加收入，降低风险

4. 保护性看跌
- 持有标的+买入Put
- 下行保护

五、风险管理

1. 仓位管理
- 单一期权仓位 < 5%总资金
- 分散投资

2. 止损原则
- 损失达到权利金50%时考虑止损
- 严格执行

3. 波动率交易
- 低波动率：买入策略
- 高波动率：卖出策略
'''
            }
        ]

        for doc in sample_docs:
            file_path = DOCUMENTS_PATH / doc['filename']
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(doc['content'].strip())
                logger.info(f"Generated sample document: {doc['filename']}")
            except Exception as e:
                logger.error(f"Failed to generate {doc['filename']}: {e}")

def main():
    import argparse

    parser = argparse.ArgumentParser(description='构建本地FAISS向量数据库')
    parser.add_argument('--rebuild', action='store_true', help='重建索引（清空后重建）')
    args = parser.parse_args()

    builder = VectorDBBuilder()
    stats = builder.build(rebuild=args.rebuild)

    print("\n" + "=" * 60)
    print("[STAT] Build Complete")
    print("=" * 60)
    print(f"Total documents: {stats['total_documents']}")
    print(f"Vector dimension: {stats['dimension']}")
    print(f"Model name: {stats['model_name']}")
    print(f"Index path: {stats.get('model_path', INDEX_PATH)}")
    print("=" * 60)

if __name__ == "__main__":
    main()
