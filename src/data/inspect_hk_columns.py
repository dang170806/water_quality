
import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/raw/hk/HK-dataset-final.csv")

df = pd.read_csv(DATA_FILE)

print("=" * 60)
print("THÔNG TIN CÁC CỘT TRONG HK DATASET")
print("=" * 60)

for i, column in enumerate(df.columns, start=1):
    print(f"\n{i}. {column}")
    print("   Data type:", df[column].dtype)
    print("   Unique values:", df[column].nunique())
    print("   Sample:", df[column].dropna().unique()[:5])

print("\n" + "=" * 60)
print("THÔNG TIN KÍCH THƯỚC")
print("=" * 60)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
