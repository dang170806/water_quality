
import pandas as pd
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "hk_baseline.csv"


WATER_FEATURES = [
    "Unionised Ammonia (mg/L)",
    "Temperature (°C)",
    "Suspended Solids (mg/L)",
    "Secchi Disc Depth (M)",
    "Salinity (psu)",
    "pH",
    "Orthophosphate Phosphorus (mg/L)",
    "Faecal Coliforms (cfu/100mL)",
    "Dissolved Oxygen (mg/L)",
    "5-day Biochemical Oxygen Demand (mg/L)"
]

CATEGORICAL_FEATURES = [
    "Depth"
]

TARGET = "Evaluation_Label"

SELECTED_COLUMNS = (
    WATER_FEATURES
    + CATEGORICAL_FEATURES
    + [TARGET]
)


def load_data():
    print("=" * 60)
    print("1. ĐỌC DỮ LIỆU HK")
    print("=" * 60)

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu: {RAW_FILE}"
        )

    df = pd.read_csv(RAW_FILE)

    print(f"Kích thước dữ liệu gốc: {df.shape}")
    print(f"Số dòng: {len(df):,}")
    print(f"Số cột: {len(df.columns)}")

    return df


def validate_columns(df):
    print("\n" + "=" * 60)
    print("2. KIỂM TRA CỘT")
    print("=" * 60)

    missing_columns = [
        col for col in SELECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Dataset thiếu các cột cần thiết:\n"
            + "\n".join(missing_columns)
        )

    print("Tất cả các cột cần thiết đều tồn tại.")


def select_features(df):
    print("\n" + "=" * 60)
    print("3. CHỌN FEATURE VÀ TARGET")
    print("=" * 60)

    baseline_df = df[SELECTED_COLUMNS].copy()

    print(f"Kích thước trước khi xử lý trùng lặp: {baseline_df.shape}")

    # Đếm số dòng trùng lặp hoàn toàn
    duplicate_count = baseline_df.duplicated().sum()

    print(f"Số dòng trùng lặp cần loại bỏ: {duplicate_count}")

    # Loại bỏ các bản sao, giữ lại dòng xuất hiện đầu tiên
    baseline_df = baseline_df.drop_duplicates(
        keep="first"
    ).reset_index(drop=True)

    print(f"Kích thước sau khi xử lý trùng lặp: {baseline_df.shape}")

    print("\nCác feature số:")
    for col in WATER_FEATURES:
        print(f" - {col}")

    print("\nCác feature phân loại:")
    for col in CATEGORICAL_FEATURES:
        print(f" - {col}")

    print(f"\nTarget: {TARGET}")

    return baseline_df



def check_data(df):
    print("\n" + "=" * 60)
    print("4. KIỂM TRA DỮ LIỆU")
    print("=" * 60)

    # Kiểm tra giá trị thiếu
    missing_values = df.isnull().sum()

    print("\nSố lượng giá trị thiếu:")
    print(missing_values[missing_values > 0])

    total_missing = int(missing_values.sum())

    print(f"\nTổng số giá trị thiếu: {total_missing}")

    # Kiểm tra dữ liệu trùng lặp
    duplicate_count = int(df.duplicated().sum())

    print(f"\nSố dòng trùng lặp hoàn toàn: {duplicate_count}")

    # Kiểm tra phân phối target
    print("\nPhân phối nhãn:")
    print(df[TARGET].value_counts())

    print("\nTỷ lệ nhãn (%):")
    print(
        (df[TARGET].value_counts(normalize=True) * 100)
        .round(2)
    )

    # Kiểm tra các giá trị Depth
    print("\nCác giá trị Depth:")
    print(df["Depth"].value_counts())

    # Kiểm tra kiểu dữ liệu
    print("\nKiểu dữ liệu:")
    print(df.dtypes)


def save_data(df):
    print("\n" + "=" * 60)
    print("5. LƯU DỮ LIỆU BASELINE")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Đã lưu file: {OUTPUT_FILE}")
    print(f"Kích thước file dữ liệu: {df.shape}")

def main():
    df = load_data()

    validate_columns(df)

    baseline_df = select_features(df)

    check_data(baseline_df)

    save_data(baseline_df)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH CHUẨN BỊ HK BASELINE")
    print("=" * 60)


if __name__ == "__main__":
    main()
