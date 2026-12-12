
import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/raw/hk/HK-dataset-final.csv")

df = pd.read_csv(DATA_FILE)

# Chuyển ngày sang datetime
df["Dates"] = pd.to_datetime(df["Dates"], errors="coerce")

print("=" * 60)
print("1. KHOẢNG THỜI GIAN")
print("=" * 60)

print("Ngày nhỏ nhất:", df["Dates"].min())
print("Ngày lớn nhất:", df["Dates"].max())
print("Số ngày không chuyển đổi được:", df["Dates"].isna().sum())

print("\n" + "=" * 60)
print("2. PHÂN BỐ THEO ĐỘ SÂU")
print("=" * 60)

print(df["Depth"].value_counts())

print("\nNhãn theo độ sâu:")
print(pd.crosstab(df["Depth"], df["Evaluation_Label"]))

print("\n" + "=" * 60)
print("3. PHÂN BỐ THEO KHU VỰC")
print("=" * 60)

print(df["Water Control Zone"].value_counts())

print("\nNhãn theo khu vực:")
print(pd.crosstab(
    df["Water Control Zone"],
    df["Evaluation_Label"]
))

print("\n" + "=" * 60)
print("4. MỐI QUAN HỆ TRẠM NƯỚC - TRẠM TRẦM TÍCH")
print("=" * 60)

print("Số trạm nước:", df["Station"].nunique())
print("Số trạm trầm tích:", df["Sed_Station"].nunique())

mapping = (
    df.groupby("Station")["Sed_Station"]
    .nunique()
    .sort_values(ascending=False)
)

print("\nSố trạm trầm tích tương ứng với mỗi trạm nước:")
print(mapping.value_counts().sort_index())

print("\nMột số cặp trạm:")
print(
    df[["Station", "Sed_Station"]]
    .drop_duplicates()
    .head(20).to_string(index=False)
)

print("\n" + "=" * 60)
print("5. PHÂN BỐ NHÃN THEO NĂM")
print("=" * 60)

df["Year"] = df["Dates"].dt.year

print(pd.crosstab(df["Year"], df["Evaluation_Label"]).tail(15))
