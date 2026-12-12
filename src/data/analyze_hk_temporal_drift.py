
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "hk_temporal_drift"
FIGURE_DIR = REPORT_DIR / "figures"

LABEL_FILE = REPORT_DIR / "yearly_label_distribution.csv"
FEATURE_FILE = REPORT_DIR / "yearly_feature_statistics.csv"
DRIFT_FILE = REPORT_DIR / "train_test_feature_drift.csv"

TARGET = "Evaluation_Label"
DATE_COLUMN = "Dates"
CUTOFF_YEAR = 2020

FEATURES = [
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


def load_data():

    print("=" * 60)
    print("1. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    required = FEATURES + [TARGET, DATE_COLUMN]

    df = df[required].copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    df = df.dropna().copy()

    df = df.drop_duplicates(
        subset=FEATURES + [TARGET, DATE_COLUMN]
    ).copy()

    df["Year"] = df[DATE_COLUMN].dt.year

    print(f"Số dòng sau xử lý: {len(df):,}")
    print(
        f"Khoảng thời gian: "
        f"{df['Year'].min()} - {df['Year'].max()}"
    )

    return df


def analyze_label_distribution(df):

    print("\n" + "=" * 60)
    print("2. PHÂN BỐ NHÃN THEO NĂM")
    print("=" * 60)

    counts = pd.crosstab(
        df["Year"],
        df[TARGET]
    )

    percentages = pd.crosstab(
        df["Year"],
        df[TARGET],
        normalize="index"
    ) * 100

    result = percentages.round(2)

    result["Samples"] = counts.sum(axis=1)

    print(result.to_string())

    result.to_csv(
        LABEL_FILE,
        encoding="utf-8-sig"
    )

    # Vẽ tỷ lệ nhãn theo năm
    percentages.plot(
        kind="line",
        marker="o",
        figsize=(12, 6)
    )

    plt.title("HK Dataset - Yearly Label Distribution")
    plt.xlabel("Year")
    plt.ylabel("Percentage (%)")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "yearly_label_distribution.png",
        dpi=300
    )

    plt.close()


def analyze_feature_statistics(df):

    print("\n" + "=" * 60)
    print("3. THỐNG KÊ FEATURE THEO NĂM")
    print("=" * 60)

    yearly = df.groupby("Year")[FEATURES].agg(
        ["mean", "median", "std"]
    )

    print(yearly.to_string())

    yearly.to_csv(
        FEATURE_FILE,
        encoding="utf-8-sig"
    )

    return yearly


def analyze_train_test_drift(df):

    print("\n" + "=" * 60)
    print("4. SO SÁNH TRAIN VÀ TEST")
    print("=" * 60)

    train = df[df["Year"] < CUTOFF_YEAR]
    test = df[df["Year"] >= CUTOFF_YEAR]

    records = []

    for feature in FEATURES:

        train_mean = train[feature].mean()
        test_mean = test[feature].mean()

        train_median = train[feature].median()
        test_median = test[feature].median()

        train_std = train[feature].std()
        test_std = test[feature].std()

        records.append({
            "Feature": feature,
            "Train_Mean": train_mean,
            "Test_Mean": test_mean,
            "Train_Median": train_median,
            "Test_Median": test_median,
            "Train_Std": train_std,
            "Test_Std": test_std,
            "Mean_Difference": test_mean - train_mean,
            "Median_Difference": test_median - train_median
        })

    result = pd.DataFrame(records)

    print(result.round(4).to_string(index=False))

    result.to_csv(
        DRIFT_FILE,
        index=False,
        encoding="utf-8-sig"
    )


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    analyze_label_distribution(df)

    analyze_feature_statistics(df)

    analyze_train_test_drift(df)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH TEMPORAL DRIFT ANALYSIS")
    print("=" * 60)

    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
