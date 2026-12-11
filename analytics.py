"""Validated analytics tools. Never eval or execute model-generated code."""
from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
import pandas as pd

MAX_UPLOAD=8*1024*1024
TOOLS={"overview","missing","groupby","trend","correlation","distribution"}
OPS={"sum","mean","median","count","min","max"}

@dataclass
class Result:
    title:str
    narrative:str
    frame:pd.DataFrame
    chart:str|None=None
    x:str|None=None
    y:str|None=None

def load_csv(raw:bytes)->pd.DataFrame:
    if not raw or len(raw)>MAX_UPLOAD or b"\x00" in raw[:2048]:
        raise ValueError("请上传有效的 CSV 文本文件（最大8MB）。")
    df=None
    for codec in ("utf-8-sig","gb18030"):
        try:
            df=pd.read_csv(BytesIO(raw),encoding=codec,nrows=80001,on_bad_lines="error")
            break
        except UnicodeError:
            continue
    if df is None:
        raise ValueError("无法识别 CSV 编码。")
    if df.empty or df.shape[0]>80000 or df.shape[1]>80:
        raise ValueError("数据限制：1至80,000行，最多80列。")
    df.columns=[str(c).strip() for c in df.columns]
    if not all(df.columns) or len(set(df.columns))!=len(df.columns):
        raise ValueError("CSV 列名必须非空且不能重复。")
    return df

def date_columns(df:pd.DataFrame)->list[str]:
    names=[]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            names.append(c)
        elif any(x in c.lower() for x in ("date","time","日期","时间")):
            values=df[c].dropna().head(40)
            if len(values) and pd.to_datetime(values,errors="coerce").notna().mean()>.75:
                names.append(c)
    return names

def schema(df:pd.DataFrame)->dict:
    """Only column metadata is sent to the language model, never data rows."""
    return {"rows":len(df),"columns":[{"name":str(c),"dtype":str(df[c].dtype),
            "null_count":int(df[c].isna().sum())} for c in df.columns],
            "numeric_columns":df.select_dtypes(include="number").columns.tolist(),
            "date_columns":date_columns(df)}

def validate_plan(df:pd.DataFrame, plan:dict)->dict:
    if not isinstance(plan,dict) or set(plan)-{"tool","column","metric","operation","frequency"}:
        raise ValueError("分析计划包含不允许的字段。")
    tool=plan.get("tool")
    if tool not in TOOLS:
        raise ValueError("未知分析工具。")
    col=plan.get("column")
    metric=plan.get("metric")
    for name,value in (("column",col),("metric",metric)):
        if value is not None and (not isinstance(value,str) or value not in df.columns):
            raise ValueError(name+" 必须是实际存在的列名。")
    op=plan.get("operation","sum")
    if op not in OPS:
        raise ValueError("不支持的聚合方式。")
    freq=plan.get("frequency","M")
    if freq not in ("D","W","M"):
        raise ValueError("不支持的时间粒度。")
    numbers=set(df.select_dtypes(include="number").columns)
    if tool in ("groupby","trend"):
        if col is None:raise ValueError("缺少分组/时间列。")
        if metric is not None and metric not in numbers:
            raise ValueError("聚合指标必须是数值列。")
        if op!="count" and metric is None:
            raise ValueError("该聚合操作需要数值列。")
    if tool=="trend" and col not in date_columns(df):
        raise ValueError("时间趋势需要可识别的日期列。")
    if tool=="distribution" and col is None:
        raise ValueError("分布工具需要指定列。")
    if tool=="correlation" and len(numbers)<2:
        raise ValueError("相关性分析至少需要两个数值列。")
    return {"tool":tool,"column":col,"metric":metric,"operation":op,"frequency":freq}

def analyze(df:pd.DataFrame, plan:dict)->Result:
    p=validate_plan(df,plan)
    tool,col,metric,op=p["tool"],p["column"],p["metric"],p["operation"]
    if tool=="overview":
        table=pd.DataFrame([{"column":c,"dtype":str(df[c].dtype),
                "non_null":int(df[c].count()),"missing_pct":round(df[c].isna().mean()*100,2)}
                for c in df.columns])
        return Result("数据概览",f"共 {len(df):,} 行、{len(df.columns)} 列。",table)
    if tool=="missing":
        table=pd.DataFrame({"column":df.columns,"missing_count":df.isna().sum().to_numpy(),
                            "missing_pct":(df.isna().mean()*100).round(2).to_numpy()})
        return Result("缺失值统计",f"缺失单元格共 {int(df.isna().sum().sum())} 个。",
                      table.sort_values("missing_count",ascending=False),"bar","column","missing_count")
    if tool=="correlation":
        table=df.select_dtypes(include="number").iloc[:,:20].corr().round(3)
        return Result("数值变量相关性","Pearson相关系数不是因果证据。",table,"heatmap")
    if tool=="distribution":
        values=df[col]
        if pd.api.types.is_numeric_dtype(values):
            table=values.dropna().head(5000).to_frame()
            return Result(f"{col} 数值分布","图表最多显示5,000条数据。",table,"hist",col)
        table=values.fillna("(缺失)").astype(str).value_counts().head(30).rename_axis(col).reset_index(name="count")
        return Result(f"{col} 类别分布","展示最多30个类别。",table,"bar",col,"count")
    if tool=="groupby":
        g=df.groupby(col,dropna=False)
        if op=="count":
            values=g.size().rename("count");y="count"
        else:
            y=f"{metric}_{op}"
            values=getattr(g[metric],op)().rename(y)
        table=values.sort_values(ascending=False).head(30).reset_index()
        table[col]=table[col].astype(str)
        return Result(f"按 {col} 分组","结果最多显示30组。",table,"bar",col,y)
    if tool=="trend":
        parsed=pd.to_datetime(df[col],errors="coerce")
        data=df.assign(_date=parsed).dropna(subset=["_date"])
        if data.empty:raise ValueError("日期列没有有效的日期。")
        period={"D":"D","W":"W","M":"MS"}[p["frequency"]]
        g=data.groupby(pd.Grouper(key="_date",freq=period))
        if op=="count":
            values=g.size().rename("count");y="count"
        else:
            y=f"{metric}_{op}"
            values=getattr(g[metric],op)().rename(y)
        table=values.dropna().reset_index().rename(columns={"_date":"date"})
        return Result("时间趋势",f"时间周期：{p['frequency']}。",table,"line","date",y)
    raise ValueError("未实现的工具。")
