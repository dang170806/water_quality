
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "hk_group_split"
MODEL_DIR = PROJECT_DIR / "models" / "saved"

MODEL_FILE = MODEL_DIR / "random_forest_hk_group_split.joblib"
REPORT_FILE = REPORT_DIR / "classification_report.txt"
MATRIX_FILE = REPORT_DIR / "confusion_matrix.csv"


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
GROUP = "Station"


def load_data():
    print("=" * 60)
    print("1. ĐỌC VÀ CHUẨN BỊ DỮ LIỆU")
    print("=" * 60)

    df = pd.read_csv(DATA_FILE)

    required_columns = FEATURES + [TARGET, GROUP]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu các cột trong dữ liệu: {missing_columns}"
        )

    df = df[required_columns].copy()
    df = df.dropna()

    print(f"Số dòng dữ liệu: {len(df):,}")
    print(f"Số Station: {df[GROUP].nunique():,}")

    print("\nPhân bố nhãn:")
    print(df[TARGET].value_counts())

    return df


def split_data(df):
    print("\n" + "=" * 60)
    print("2. CHIA TRAIN / TEST THEO STATION")
    print("=" * 60)

    X = df[FEATURES]
    y = df[TARGET]
    groups = df[GROUP]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_stations = set(groups.iloc[train_idx])
    test_stations = set(groups.iloc[test_idx])

    print(f"Train rows: {len(X_train):,}")
    print(f"Test rows: {len(X_test):,}")

    print(f"Train stations: {len(train_stations)}")
    print(f"Test stations: {len(test_stations)}")

    overlap = train_stations.intersection(test_stations)

    print(f"Station xuất hiện ở cả hai tập: {len(overlap)}")

    print("\nPhân bố nhãn trong test:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


def build_model():
    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer,
             CATEGORICAL_FEATURES)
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


def evaluate_model(model, X_test, y_test):
    print("\n" + "=" * 60)
    print("3. ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 60)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted"
    )
    balanced_acc = balanced_accuracy_score(
        y_test, predictions
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    classes = sorted(y_test.unique())

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=classes,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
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

    return predictions


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    print("\n" + "=" * 60)
    print("3. HUẤN LUYỆN RANDOM FOREST")
    print("=" * 60)

    model = build_model()
    model.fit(X_train, y_train)

    print("Huấn luyện hoàn tất.")

    evaluate_model(model, X_test, y_test)

    joblib.dump(model, MODEL_FILE)

    print(f"\nĐã lưu model: {MODEL_FILE}")
    print(f"Đã lưu report: {REPORT_FILE}")
    print(f"Đã lưu confusion matrix: {MATRIX_FILE}")


if __name__ == "__main__":
    main()
