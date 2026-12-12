
import pandas as pd
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)


# ============================================================
# 1. CẤU HÌNH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

MODEL_DIR = PROJECT_DIR / "models" / "saved"

REPORT_DIR = (
    PROJECT_DIR
    / "reports"
    / "hk_training_comparison"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

CATEGORICAL_FEATURES = ["Depth"]

TARGET = "Evaluation_Label"
DATE_COLUMN = "Dates"


# ============================================================
# 2. ĐỌC TEST DATA
# ============================================================

def load_test_data():

    df = pd.read_csv(DATA_FILE)

    columns = (
        FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET, DATE_COLUMN]
    )

    df = df[columns].copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    df = df.dropna().copy()

    df["Year"] = df[DATE_COLUMN].dt.year

    test = df[df["Year"] >= 2020].copy()

    print("Số mẫu test:", len(test))

    return test


# ============================================================
# 3. ĐÁNH GIÁ THEO TỪNG NĂM
# ============================================================

def evaluate_yearly(model, model_name, test):

    records = []

    X = test[
        FEATURES + CATEGORICAL_FEATURES
    ]

    y = test[TARGET]

    predictions = model.predict(X)

    prediction_data = test[
        ["Year", TARGET]
    ].copy()

    prediction_data["Prediction"] = predictions

    for year in sorted(prediction_data["Year"].unique()):

        year_data = prediction_data[
            prediction_data["Year"] == year
        ]

        y_true = year_data[TARGET]
        y_pred = year_data["Prediction"]

        records.append({
            "Model": model_name,
            "Year": int(year),
            "Samples": len(year_data),

            "Accuracy": accuracy_score(
                y_true,
                y_pred
            ),

            "Macro_F1": f1_score(
                y_true,
                y_pred,
                average="macro"
            ),

            "Weighted_F1": f1_score(
                y_true,
                y_pred,
                average="weighted"
            ),

            "Balanced_Accuracy": balanced_accuracy_score(
                y_true,
                y_pred
            )
        })

    return records


# ============================================================
# 4. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("1. ĐỌC DỮ LIỆU TEST")
    print("=" * 60)

    test = load_test_data()

    print("\n" + "=" * 60)
    print("2. LOAD MODEL")
    print("=" * 60)

    model_a = joblib.load(
        MODEL_DIR / "model_a_hk.joblib"
    )

    model_b = joblib.load(
        MODEL_DIR / "model_b_hk.joblib"
    )

    print("Đã load Model A và Model B.")

    print("\n" + "=" * 60)
    print("3. ĐÁNH GIÁ THEO TỪNG NĂM")
    print("=" * 60)

    records = []

    records.extend(
        evaluate_yearly(
            model_a,
            "Model_A",
            test
        )
    )

    records.extend(
        evaluate_yearly(
            model_b,
            "Model_B",
            test
        )
    )

    results = pd.DataFrame(records)

    results.to_csv(
        REPORT_DIR / "yearly_model_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(results.to_string(index=False))

    print("\nĐã lưu:")
    print(
        REPORT_DIR / "yearly_model_comparison.csv"
    )


if __name__ == "__main__":
    main()
