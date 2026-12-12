
import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/raw/hk/HK-dataset-final.csv")
df = pd.read_csv(DATA_FILE)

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

# Đếm số bộ giá trị trầm tích khác nhau
# trong cùng một trạm trầm tích và ngày.
group = df.groupby(["Sed_Station", "Dates"])[sediment_columns]

unique_sets = group.apply(
    lambda x: len(x.drop_duplicates())
)

print("=" * 60)
print("1. SỐ BỘ GIÁ TRỊ TRẦM TÍCH KHÁC NHAU")
print("=" * 60)
print(unique_sets.describe())

print("\nSố nhóm có nhiều hơn 1 bộ giá trị:",
      (unique_sets > 1).sum())

print("\nTỷ lệ nhóm chỉ có 1 bộ giá trị:",
      (unique_sets == 1).mean())

# Kiểm tra một vài nhóm có nhiều dòng
print("\n" + "=" * 60)
print("2. VÍ DỤ CÁC NHÓM CÓ NHIỀU DÒNG")
print("=" * 60)

counts = df.groupby(["Sed_Station", "Dates"]).size()
examples = counts[counts >= 3].head(5).index

for station, date in examples:
    rows = df[
        (df["Sed_Station"] == station) &
        (df["Dates"] == date)
    ]

    print(f"\nSed_Station: {station} | Date: {date}")
    print(rows[["Station", "Depth"] + sediment_columns].to_string(index=False))
