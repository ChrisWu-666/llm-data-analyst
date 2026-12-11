"""Streamlit portfolio: natural language -> safe tool plan -> pandas -> chart."""
from __future__ import annotations
import hashlib
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from analytics import load_csv, schema, analyze
from planner import answer

st.set_page_config(page_title="LLM Data Analyst",page_icon="📊",layout="wide")
st.title("📊 LLM 智能数据分析助手")
st.caption("自然语言数据分析 · 工具白名单 · 可选真实大模型 · Pandas + Plotly")

@st.cache_data
def demo():
    rng=np.random.default_rng(42)
    n=480
    cities=rng.choice(["上海","杭州","南京","苏州"],size=n)
    categories=rng.choice(["食品","日用品","数码","服饰"],size=n)
    quantity=rng.integers(1,7,size=n)
    price=np.round(rng.uniform(12,420,size=n),2)
    return pd.DataFrame({
        "order_id":range(10001,10001+n),
        "order_date":pd.Timestamp("2025-01-01")+pd.to_timedelta(rng.integers(0,340,size=n),unit="D"),
        "city":cities,"category":categories,"quantity":quantity,
        "sales":np.round(quantity*price,2),
        "cost":np.round(quantity*price*rng.uniform(.4,.8,size=n),2)
    })

with st.sidebar:
    st.header("1 · 数据来源")
    upload=st.file_uploader("上传 CSV（最大8MB）",type=["csv"])
    st.caption("不上传时，默认使用480条随机生成的电商示例订单。")
    st.divider()
    st.header("2 · 分析模式")
    mode=st.radio("选择",["离线演示（免费）","OpenAI 模型模式"])
    key=None
    if mode.startswith("OpenAI"):
        key=st.text_input("输入你自己的 OpenAI API Key",type="password")
        model=st.selectbox("模型",["gpt-4o-mini","gpt-4o"])
        if not key:st.warning("真实LLM模式需要 API Key。")
    else:model="gpt-4o-mini"
    st.divider()
    st.caption("隐私：LLM模式仅发送问题和字段元信息；不要上传包含秘密、身份信息或机密业务数据的CSV。")
    st.caption("示例订单为人工合成，并非真实企业经营数据。")

try:
    df=load_csv(upload.getvalue()) if upload is not None else demo()
except Exception as error:
    st.error(f"无法读取 CSV：{error}")
    st.stop()

dataset_hash=hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes()).hexdigest()
if st.session_state.get("dataset_hash")!=dataset_hash:
    st.session_state.pop("answer",None)
    st.session_state.dataset_hash=dataset_hash

info=schema(df)
x,y,z,w=st.columns(4)
x.metric("数据行数",f"{len(df):,}")
y.metric("字段数",len(df.columns))
z.metric("数值字段",len(info["numeric_columns"]))
w.metric("缺失值",int(df.isna().sum().sum()))
with st.expander("数据预览与字段说明",expanded=True):
    st.dataframe(df.head(20),hide_index=True,use_container_width=True)

st.subheader("用自然语言分析数据")
examples=[
    "数据有多少行？",
    "哪些字段有缺失值？",
    "按 category 分组求 sales 的总和",
    "按月查看 order_date 的 sales 趋势",
    "sales 的分布如何？",
    "各数值字段之间的相关性如何？",
]
selected=st.selectbox("快速示例",["自定义提问"]+examples)
typed=st.text_input("请输入你的问题（列名尽量与数据一致）",max_chars=1200)
question=typed.strip() or (selected if selected!="自定义提问" else "")
if st.button("开始分析",type="primary",use_container_width=True):
    if not question:
        st.warning("请先填写问题。")
    elif mode.startswith("OpenAI") and not key:
        st.error("需要自己的API Key；也可切换离线演示。")
    else:
        try:
            plan,explanation=answer(question,df,key=key if mode.startswith("OpenAI") else None,model=model)
            result=analyze(df,plan)
            st.session_state.answer=(question,plan,explanation,result)
        except Exception as error:
            st.error(f"分析失败：{error}")

if "answer" in st.session_state:
    original,plan,description,result=st.session_state.answer
    st.divider()
    st.subheader(result.title)
    st.info(result.narrative)
    st.caption(description)
    with st.expander("查看工具计划（面试可讲解）"):
        st.json(plan)
        st.write("自然语言 → JSON工具参数 → 白名单验证 → Pandas统计 → Plotly可视化")
    if result.chart and not result.frame.empty:
        try:
            if result.chart=="bar":
                figure=px.bar(result.frame.head(30),x=result.x,y=result.y)
            elif result.chart=="line":
                figure=px.line(result.frame,x=result.x,y=result.y,markers=True)
            elif result.chart=="hist":
                figure=px.histogram(result.frame,x=result.x,nbins=30)
            else:
                figure=px.imshow(result.frame,text_auto=True,color_continuous_scale="RdBu",zmin=-1,zmax=1)
            st.plotly_chart(figure,use_container_width=True)
        except Exception as error:
            st.warning(f"图表不可用，仍可查看统计表：{error}")
    st.dataframe(result.frame,use_container_width=True)
    st.download_button("下载分析结果 CSV",result.frame.to_csv(index=True if result.chart=="heatmap" else False).encode("utf-8-sig"),file_name="analysis_result.csv",mime="text/csv")
st.divider()
st.caption("作品集 MVP：不是自主多步 Agent；未执行模型生成的 Python/SQL。")
