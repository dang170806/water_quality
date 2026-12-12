
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

MODEL_FILE = (
    PROJECT_DIR / "models" / "saved"
    / "random_forest_hk_temporal_split.joblib"
)

REPORT_DIR = PROJECT_DIR / "reports" / "hk_temporal_split"
OUTPUT_FILE = REPORT_DIR / "yearly_performance.csv"

DATE_COLUMN = "Dates"
TARGET = "Evaluation_Label"

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = ["Depth"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CLASS_NAMES = [
    "Không nuôi được",
    "Trung tính",
    "Nuôi được"
]


def load_data():

    print("=" * 60)
    print("1. ĐỌC DỮ LIỆU TEST")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    columns = FEATURES + [TARGET, DATE_COLUMN]
    df = df[columns].copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    df = df.dropna().copy()

    df = df.drop_duplicates(
        subset=FEATURES + [TARGET, DATE_COLUMN]
    ).copy()

    df["Year"] = df[DATE_COLUMN].dt.year

    # Chỉ lấy giai đoạn test từ năm 2020
    df = df[df["Year"] >= 2020].copy()

    print(f"Số dòng test: {len(df):,}")
    print(
        f"Các năm: "
        f"{df['Year'].min()} - {df['Year'].max()}"
    )

    return df


def analyze_yearly_performance(model, df):

    print("\n" + "=" * 60)
    print("2. ĐÁNH GIÁ THEO TỪNG NĂM")
    print("=" * 60)

    results = []

    for year in sorted(df["Year"].unique()):

        year_df = df[df["Year"] == year]

        X_year = year_df[FEATURES]
        y_year = year_df[TARGET]

        predictions = model.predict(X_year)

        accuracy = accuracy_score(
            y_year,
            predictions
        )

        macro_f1 = f1_score(
            y_year,
            predictions,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0
        )

        balanced_acc = balanced_accuracy_score(
            y_year,
            predictions
        )

        report = classification_report(
            y_year,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )

        row = {
            "Year": year,
            "Samples": len(year_df),
            "Accuracy": accuracy,
            "Macro_F1": macro_f1,
            "Balanced_Accuracy": balanced_acc
        }

        # Tỷ lệ thực tế và Recall của từng lớp
        for class_name in CLASS_NAMES:

            actual_ratio = (
                (y_year == class_name).sum()
                / len(y_year)
            )

            row[f"Actual_{class_name}_Ratio"] = actual_ratio

            row[f"Recall_{class_name}"] = (
                report[class_name]["recall"]
            )

            row[f"F1_{class_name}"] = (
                report[class_name]["f1-score"]
            )

        results.append(row)

    result_df = pd.DataFrame(results)

    print("\nKẾT QUẢ THEO NĂM:")

    display_columns = [
        "Year",
        "Samples",
        "Accuracy",
        "Macro_F1",
        "Balanced_Accuracy"
    ]

    print(
        result_df[display_columns].to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Macro_F1": "{:.4f}".format,
                "Balanced_Accuracy": "{:.4f}".format
            }
        )
    )

    return result_df


def save_results(result_df):

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nĐã lưu kết quả: {OUTPUT_FILE}")


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Đang tải Temporal Split model...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {MODEL_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    print("Đã tải model thành công.")

    df = load_data()

    result_df = analyze_yearly_performance(
        model,
        df
    )

    save_results(result_df)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH PHÂN TÍCH THEO NĂM")
    print("=" * 60)


if __name__ == "__main__":
    main()
