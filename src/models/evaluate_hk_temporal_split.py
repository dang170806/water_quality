
import pandas as pd
import joblib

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


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "hk_temporal_split"
MODEL_DIR = PROJECT_DIR / "models" / "saved"

MODEL_FILE = MODEL_DIR / "random_forest_hk_temporal_split.joblib"
REPORT_FILE = REPORT_DIR / "classification_report.txt"
MATRIX_FILE = REPORT_DIR / "confusion_matrix.csv"

CUTOFF_YEAR = 2020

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

TARGET = "Evaluation_Label"
DATE_COLUMN = "Dates"

CLASS_NAMES = [
    "Không nuôi được",
    "Trung tính",
    "Nuôi được"
]


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

def load_data():

    print("=" * 60)
    print("1. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    required_columns = (
        FEATURES + [TARGET, DATE_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu các cột: {missing_columns}"
        )

    # Chỉ giữ các cột cần thiết
    df = df[required_columns].copy()

    # Chuyển Dates thành datetime
    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    invalid_dates = df[DATE_COLUMN].isna().sum()

    print(f"Số dòng ban đầu: {len(df):,}")
    print(f"Số ngày không hợp lệ: {invalid_dates:,}")

    # Loại dòng thiếu dữ liệu
    before_dropna = len(df)
    df = df.dropna().copy()

    print(
        f"Số dòng bị loại do thiếu dữ liệu: "
        f"{before_dropna - len(df):,}"
    )

    # Loại các quan sát trùng hoàn toàn
    # trong các feature, target và ngày quan trắc
    before_dedup = len(df)

    df = df.drop_duplicates(
        subset=FEATURES + [TARGET, DATE_COLUMN]
    ).copy()

    print(
        f"Số dòng trùng bị loại: "
        f"{before_dedup - len(df):,}"
    )

    # Tạo cột năm để chia dữ liệu
    df["Year"] = df[DATE_COLUMN].dt.year

    print(f"\nSố dòng sau xử lý: {len(df):,}")
    print(
        f"Khoảng thời gian: "
        f"{df[DATE_COLUMN].min().date()} "
        f"đến {df[DATE_COLUMN].max().date()}"
    )

    print("\nPhân bố dữ liệu theo năm:")
    print(df["Year"].value_counts().sort_index())

    print("\nPhân bố nhãn toàn bộ dữ liệu:")
    print(df[TARGET].value_counts())

    return df


# ============================================================
# 3. TEMPORAL SPLIT
# ============================================================

def split_data(df):

    print("\n" + "=" * 60)
    print("2. CHIA DỮ LIỆU THEO THỜI GIAN")
    print("=" * 60)

    train_df = df[
        df["Year"] < CUTOFF_YEAR
    ].copy()

    test_df = df[
        df["Year"] >= CUTOFF_YEAR
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Train hoặc test không có dữ liệu. "
            "Hãy kiểm tra lại CUTOFF_YEAR."
        )

    X_train = train_df[FEATURES]
    X_test = test_df[FEATURES]

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    print(
        f"Train: trước năm {CUTOFF_YEAR}"
    )

    print(
        f"Test: từ năm {CUTOFF_YEAR} trở đi"
    )

    print(f"\nTrain rows: {len(X_train):,}")
    print(f"Test rows: {len(X_test):,}")

    print(
        f"Train years: "
        f"{train_df['Year'].min()} - "
        f"{train_df['Year'].max()}"
    )

    print(
        f"Test years: "
        f"{test_df['Year'].min()} - "
        f"{test_df['Year'].max()}"
    )

    print("\nPhân bố nhãn TRAIN:")
    print(y_train.value_counts())

    print("\nPhân bố nhãn TEST:")
    print(y_test.value_counts())

    missing_classes = (
        set(CLASS_NAMES) - set(y_train.unique())
    )

    if missing_classes:
        raise ValueError(
            f"Train thiếu các lớp: {missing_classes}"
        )

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. BUILD RANDOM FOREST
# ============================================================

def build_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model


# ============================================================
# 5. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    print("\n" + "=" * 60)
    print("4. ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 60)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        labels=CLASS_NAMES,
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        labels=CLASS_NAMES,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test, predictions
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_NAMES
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    print("\nConfusion Matrix:")
    print(matrix_df)

    REPORT_FILE.write_text(
        report,
        encoding="utf-8"
    )

    matrix_df.to_csv(
        MATRIX_FILE,
        encoding="utf-8-sig"
    )


# ============================================================
# 6. MAIN
# ============================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    print("\n" + "=" * 60)
    print("3. HUẤN LUYỆN RANDOM FOREST")
    print("=" * 60)

    model = build_model()

    model.fit(
        X_train,
        y_train
    )

    print("Huấn luyện hoàn tất.")

    evaluate_model(
        model,
        X_test,
        y_test
    )

    joblib.dump(
        model,
        MODEL_FILE
    )

    print(f"\nĐã lưu model: {MODEL_FILE}")
    print(f"Đã lưu report: {REPORT_FILE}")
    print(f"Đã lưu confusion matrix: {MATRIX_FILE}")

    print("\n" + "=" * 60)
    print("HOÀN THÀNH TEMPORAL SPLIT")
    print("=" * 60)


if __name__ == "__main__":
    main()
