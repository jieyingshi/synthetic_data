from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

import pandas as pd
df = pd.read_csv(r"C:\Users\ASUS\Desktop\合成数据\synthetic_data\cardia_baseline.csv")
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(data=df)
# 设置主键
metadata.set_primary_key("PID")
# 设置分类变量列
categorical_columns = [
    "A01SEX", "A01RACE1", "hypertension_subtype_y0", "anti_HTN",
    "Fhis_HTN", "smk", "glu_disorder", "HTN",
     "alco", "Depression", "marital"
]

for col in categorical_columns:
    metadata.update_column(column_name=col, sdtype="categorical")

# from tabulate import tabulate
# import math
# fields = metadata.to_dict()["columns"]
# primary_key = metadata.to_dict().get("primary_key", None)
# # 5. 整理表格内容
# summary = []
# for col, info in fields.items():
#     type_str = info["sdtype"]
#     if col == primary_key:
#         type_str += " (primary key)"
#     summary.append([col, type_str])
# n_cols = 4
# # 1. 每一列分配多少行
# num_fields = len(summary)
# rows_per_col = math.ceil(num_fields / n_cols)
# # 2. 拆分字段为多列结构
# columns_split = [summary[i:i+rows_per_col] for i in range(0, num_fields, rows_per_col)]
# # 3. 对齐各列长度（填空）
# max_len = max(len(col) for col in columns_split)
# for col in columns_split:
#     while len(col) < max_len:
#         col.append(["", ""])
# # 4. 合并列（按行拼接）
# final_table = []
# for row in zip(*columns_split):
#     final_table.append(sum(row, []))  # 扁平化每行数据
# # 5. 拼接标题
# headers_multi = []
# for i in range(n_cols):
#     headers_multi += [f"字段名_{i+1}", f"类型_{i+1}"]
# # 6. 打印多列表格
# print(tabulate(final_table, headers=headers_multi, tablefmt="fancy_grid"))

from sdv.single_table import CTGANSynthesizer
synthesizer = CTGANSynthesizer(metadata, epochs=500)
import time
print("🚀 开始训练 CTGAN 模型...")
start = time.time()
synthesizer.fit(df)
end = time.time()
print(f"✅ 训练完成，耗时：{round(end - start, 2)} 秒")
synthetic_data = synthesizer.sample(num_rows=45000)
synthetic_data.to_csv(r"C:\Users\ASUS\Desktop\合成数据\synthetic_data\合成结果.csv", index=False)


from sdv.evaluation.single_table import run_diagnostic, evaluate_quality, get_column_plot

real_obese = df[df["A20BMI"] >= 35]
synthetic_obese = synthetic_data[synthetic_data["A20BMI"] >= 35]

diagnostic = run_diagnostic(
    real_data=real_obese,
    synthetic_data=synthetic_obese,
    metadata=metadata
)
print(diagnostic.get_properties())
quality_report = evaluate_quality(
    real_obese,
    synthetic_obese,
    metadata
)
quality_report.get_details('Column Shapes')
