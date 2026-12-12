
from pathlib import Path
import pandas as pd
import json

# Đường dẫn dữ liệu gốc
RAW_DIR = Path("data/raw")

# Nơi lưu báo cáo
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read_dataset(file_path):
    """
    Đọc CSV hoặc Excel.
    """

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]

        for encoding in encodings:
            try:
                return pd.read_csv(
                    file_path,
                    encoding=encoding,
                    sep=None,
                    engine="python"
                )
            except UnicodeDecodeError:
                continue

        raise ValueError(f"Cannot decode file: {file_path}")

    elif suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)

    else:
        return None


def inspect_dataset(file_path):
    """
    Kiểm tra tổng quan một dataset.
    """

    df = read_dataset(file_path)

    if df is None:
        return None

    print("\n" + "=" * 60)
    print(f"DATASET: {file_path.name}")
    print("=" * 60)

    # 1. Kích thước
    print("\n[1] SHAPE")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    # 2. Kiểu dữ liệu
    print("\n[2] DATA TYPES")
    print(df.dtypes)

    # 3. Missing values
    print("\n[3] MISSING VALUES")

    missing = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percent": df.isnull().mean() * 100
    })

    print(
        missing.sort_values(
            "missing_percent",
            ascending=False
        )
    )

    # 4. Duplicates
    print("\n[4] DUPLICATES")

    print("Duplicated rows:", df.duplicated().sum())

    # 5. Thống kê các cột số
    print("\n[5] NUMERIC STATISTICS")

    print(df.describe().T)

    # 6. Lưu báo cáo
    report = {
        "file_name": file_path.name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "dtypes": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
        "missing": {
            col: {
                "count": int(df[col].isna().sum()),
                "percent": float(
                    df[col].isna().mean() * 100
                )
            }
            for col in df.columns
        },
        "duplicate_rows": int(df.duplicated().sum())
    }

    output_file = (
        REPORT_DIR /
        f"{file_path.stem}_report.json"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\nReport saved:", output_file)

    return df


def main():

    files = [
        file for file in RAW_DIR.rglob("*")
        if file.suffix.lower() in [
            ".csv", ".xlsx", ".xls"
        ]
    ]

    if not files:
        print("No dataset files found!")
        return

    for file in files:
        try:
            inspect_dataset(file)
        except Exception as error:
            print(f"Error reading {file}: {error}")


if __name__ == "__main__":
    main()
