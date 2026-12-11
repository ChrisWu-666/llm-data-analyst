# LLM Data Analyst · 智能数据分析助手

通过自然语言分析 CSV：**上传文件 → 选择安全工具 → Pandas 计算 → Plotly 图表**。这是适合 AI 应用工程师求职展示的可解释 MVP。

## 已实现
- 离线规则模式（**不调用 LLM**，无需密钥）和 OpenAI 大模型模式（用户自己提供 API Key）
- 数据概览、缺失值、分组汇总、时间趋势、相关性、数值分布
- JSON 分析计划白名单、列名/参数校验，**不执行 LLM 生成的任意代码**
- 上传 8 MB、80,000 行、80 列限制；中文 CSV 编码支持
- Streamlit + Pandas + Plotly，CSV 结果导出，内置**人工合成**电商示例数据

## 本地启动

```bash
pip install -r requirements.txt
streamlit run app.py
```

打开 http://localhost:8501。离线模式直接可用；LLM 模式需自己提供 OpenAI API Key，调用可能产生费用。不要将密钥提交 GitHub。

## 测试

```bash
python -m unittest discover -s tests -v
```

## 技术架构

```
用户自然语言 → planner.py（规则/可选 OpenAI 结构化输出）
        → analytics.py（白名单工具 + 参数验证 + Pandas）
        → app.py（结果、Plotly 图表、CSV 导出）
```

## 项目说明

- 本项目使用**合成**零售数据，不代表真实企业经营指标。
- 离线规则模式不属于大模型推理；在线使用大模型必须显式提供 API Key。
- 不包含自主多步复杂 Agent、RAG、生产级身份认证或数据库，避免过度声称。
- 个人演示用途；公开部署时建议不要上传敏感客户数据。
