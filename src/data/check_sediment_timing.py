
import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/raw/hk/HK-dataset-final.csv")

df = pd.read_csv(DATA_FILE)
df["Dates"] = pd.to_datetime(df["Dates"], errors="coerce")

sediment_columns = [
    "Zinc (mg/kg)",
    "Total Cyanide (mg/kg)",
    "Mercury (mg/kg)",
    "Lead (mg/kg)",
    "Copper (mg/kg)",
    "Chromium (mg/kg)",
    "Chemical Oxygen Demand (mg/kg)",
    "Cadmium (mg/kg)",
    "Arsenic (mg/kg)"
]

print("=" * 60)
print("1. SỐ NGÀY ĐO TRẦM TÍCH THEO TRẠM")
print("=" * 60)

for col in sediment_columns:
    print(f"\n{col}")
    print(
        df.groupby("Sed_Station")["Dates"]
        .nunique()
        .describe()
    )

print("\n" + "=" * 60)
print("2. SỐ GIÁ TRỊ KHÁC NHAU THEO TRẠM TRẦM TÍCH")
print("=" * 60)

for col in sediment_columns:
    print(f"\n{col}")
    print(
        df.groupby("Sed_Station")[col]
        .nunique()
        .describe()
    )

print("\n" + "=" * 60)
print("3. KIỂM TRA SỐ MẪU NƯỚC TRÊN MỖI CẶP TRẠM - NGÀY")
print("=" * 60)

counts = (
    df.groupby(["Station", "Sed_Station", "Dates"])
    .size()
)

print(counts.describe())
print("Số cặp trạm-ngày có nhiều hơn 1 dòng:", (counts > 1).sum())

print("\n" + "=" * 60)
print("4. MỘT SỐ GIÁ TRỊ TRẦM TÍCH THEO THỜI GIAN")
print("=" * 60)

print(
    df.sort_values("Dates")[
        ["Station", "Sed_Station", "Dates"] + sediment_columns[:3]
    ].head(20).to_string(index=False)
)
