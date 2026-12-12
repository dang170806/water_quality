
import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/raw/hk/HK-dataset-final.csv")

df = pd.read_csv(DATA_FILE)

print("Kích thước dữ liệu:", df.shape)

print("\n1. Phân bố Evaluation_Label:")
print(df["Evaluation_Label"].value_counts())

print("\n2. Thống kê Final_Score theo nhãn:")
print(
    df.groupby("Evaluation_Label")["Final_Score"]
    .agg(["count", "min", "max", "mean", "median"])
)

print("\n3. Số giá trị Final_Score khác nhau theo nhãn:")
print(
    df.groupby("Evaluation_Label")["Final_Score"]
    .nunique()
)

print("\n4. Một số mẫu dữ liệu:")
print(
    df[["Final_Score", "Evaluation_Label"]]
    .sample(15, random_state=42)
    .sort_values("Final_Score")
)
