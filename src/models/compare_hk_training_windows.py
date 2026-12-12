
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib


# ============================================================
# 1. CẤU HÌNH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "hk_training_comparison"
MODEL_DIR = PROJECT_DIR / "models" / "saved"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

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
NUMERIC_FEATURES = FEATURES

TARGET = "Evaluation_Label"
DATE_COLUMN = "Dates"

TEST_START_YEAR = 2020
RECENT_START_YEAR = 2015


# ============================================================
# 2. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU
# ============================================================

def load_data():

    print("=" * 60)
    print("1. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    columns = FEATURES + [
        "Depth",
        TARGET,
        DATE_COLUMN
    ]

    df = df[columns].copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    invalid_dates = df[DATE_COLUMN].isna().sum()

    df = df.dropna().copy()

    df["Year"] = df[DATE_COLUMN].dt.year

    print(f"Số dòng ban đầu: {len(pd.read_csv(DATA_FILE)):,}")
    print(f"Số ngày không hợp lệ: {invalid_dates:,}")
    print(f"Số dòng sau xử lý: {len(df):,}")

    print("\nPhân chia dữ liệu:")

    train_a = df[df["Year"] < TEST_START_YEAR].copy()

    train_b = df[
        (df["Year"] >= RECENT_START_YEAR)
        & (df["Year"] < TEST_START_YEAR)
    ].copy()

    test = df[df["Year"] >= TEST_START_YEAR].copy()

    print(
        f"Model A - 1986-2019: "
        f"{len(train_a):,} dòng"
    )

    print(
        f"Model B - 2015-2019: "
        f"{len(train_b):,} dòng"
    )

    print(
        f"Test - 2020-2024: "
        f"{len(test):,} dòng"
    )

    return train_a, train_b, test


# ============================================================
# 3. XÂY DỰNG RANDOM FOREST
# ============================================================

def build_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                NUMERIC_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),

            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    return model


# ============================================================
# 4. HUẤN LUYỆN VÀ ĐÁNH GIÁ
# ============================================================

def train_and_evaluate(
    model_name,
    train_data,
    test_data
):

    print("\n" + "=" * 60)
    print(f"HUẤN LUYỆN {model_name}")
    print("=" * 60)

    X_train = train_data[
        FEATURES + CATEGORICAL_FEATURES
    ]

    y_train = train_data[TARGET]

    X_test = test_data[
        FEATURES + CATEGORICAL_FEATURES
    ]

    y_test = test_data[TARGET]

    model = build_model()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    labels = sorted(
        set(y_test.unique()) | set(y_pred)
    )

    print(f"Train samples: {len(train_data):,}")
    print(f"Test samples: {len(test_data):,}")

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    print("\nClassification Report:")

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    )

    print(report)

    print("Confusion Matrix:")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    print(cm)

    # Lưu model
    model_path = (
        MODEL_DIR
        / f"{model_name.lower()}_hk.joblib"
    )

    joblib.dump(model, model_path)

    # Lưu classification report
    report_path = (
        REPORT_DIR
        / f"{model_name.lower()}_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # Lưu confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_df.to_csv(
        REPORT_DIR
        / f"{model_name.lower()}_confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    return {
        "Model": model_name,
        "Train_Start": int(train_data["Year"].min()),
        "Train_End": int(train_data["Year"].max()),
        "Train_Samples": len(train_data),
        "Test_Samples": len(test_data),
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Balanced_Accuracy": balanced_acc
    }


# ============================================================
# 5. SO SÁNH HAI MÔ HÌNH
# ============================================================

def main():

    train_a, train_b, test = load_data()

    results = []

    result_a = train_and_evaluate(
        "Model_A",
        train_a,
        test
    )

    results.append(result_a)

    result_b = train_and_evaluate(
        "Model_B",
        train_b,
        test
    )

    results.append(result_b)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("KẾT QUẢ SO SÁNH")
    print("=" * 60)

    print(
        comparison.to_string(index=False)
    )

    print("\nĐã lưu kết quả tại:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
