
import pandas as pd
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "hk_baseline.csv"
)


def main():
    df = pd.read_csv(DATA_FILE)

    print("=" * 60)
    print("1. KIỂM TRA CÁC DÒNG TRÙNG LẶP")
    print("=" * 60)

    duplicated = df[df.duplicated(keep=False)]

    print("Tổng số dòng thuộc nhóm trùng lặp:", len(duplicated))

    print("\nCác dòng trùng lặp:")
    print(duplicated.to_string(index=False))

    print("\n" + "=" * 60)
    print("2. KIỂM TRA SỐ LẦN XUẤT HIỆN")
    print("=" * 60)

    if not duplicated.empty:
        counts = (
            duplicated
            .value_counts()
            .reset_index(name="Occurrences")
        )

        print(counts.to_string(index=False))
    else:
        print("Không có dòng trùng lặp.")


if __name__ == "__main__":
    main()
