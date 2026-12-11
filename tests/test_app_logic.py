import unittest
from io import BytesIO
import pandas as pd
from analytics import load_csv,schema,validate_plan,analyze
from planner import answer

class AnalystTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({
            "city":["上海","杭州","上海","南京"],
            "category":["A","B","A","B"],
            "sales":[10.,20.,30.,40.],
            "cost":[5.,11.,16.,21.],
            "order_date":["2025-01-01","2025-01-02","2025-02-03","2025-02-04"],
        })

    def test_csv(self):
        df=load_csv(b"city,sales\nA,2\nB,3\n")
        self.assertEqual(len(df),2)

    def test_reject_binary(self):
        with self.assertRaises(ValueError):
            load_csv(b"\x00\x01\x02")

    def test_schema_no_raw_rows(self):
        result=schema(self.df)
        self.assertIn("numeric_columns",result)
        self.assertNotIn("上海",repr(result))

    def test_groupby(self):
        result=analyze(self.df,{"tool":"groupby","column":"city","metric":"sales","operation":"sum"})
        self.assertAlmostEqual(float(result.frame.loc[result.frame.city=="上海","sales_sum"].iloc[0]),40)

    def test_missing(self):
        df=self.df.copy()
        df.loc[0,"sales"]=None
        result=analyze(df,{"tool":"missing"})
        self.assertEqual(result.frame.loc[result.frame.column=="sales","missing_count"].iloc[0],1)

    def test_trend(self):
        result=analyze(self.df,{"tool":"trend","column":"order_date","metric":"sales","operation":"sum","frequency":"M"})
        self.assertEqual(len(result.frame),2)

    def test_correlation(self):
        result=analyze(self.df,{"tool":"correlation"})
        self.assertEqual(result.chart,"heatmap")

    def test_distribution(self):
        result=analyze(self.df,{"tool":"distribution","column":"sales"})
        self.assertEqual(result.chart,"hist")

    def test_offline_explicit(self):
        plan,explanation=answer("按 city 分组求 sales 的总和",self.df)
        self.assertEqual(plan["tool"],"groupby")
        self.assertIn("未调用大模型",explanation)

    def test_no_code_execution(self):
        with self.assertRaises(ValueError):
            validate_plan(self.df,{"tool":"exec","code":"print(1)"})

    def test_unrecognized_column(self):
        with self.assertRaises(ValueError):
            validate_plan(self.df,{"tool":"distribution","column":"secret"})

if __name__=="__main__":unittest.main()
