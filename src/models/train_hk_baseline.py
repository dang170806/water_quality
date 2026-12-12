
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# 1. KHAI BÁO ĐƯỜNG DẪN VÀ CẤU HÌNH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "hk_baseline.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "hk_baseline"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_DIR = PROJECT_DIR / "models" / "saved"

RANDOM_STATE = 42
TEST_SIZE = 0.2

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

CATEGORICAL_FEATURES = [
    "Depth"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LABELS = [
    "Không nuôi được",
    "Trung tính",
    "Nuôi được"
]


# ============================================================
# 2. ĐỌC DỮ LIỆU
# ============================================================

def load_data():
    print("=" * 60)
    print("1. ĐỌC DỮ LIỆU")
    print("=" * 60)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    print(f"Kích thước dữ liệu: {df.shape}")

    # Kiểm tra dữ liệu thiếu
    if df[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError(
            "Dữ liệu còn giá trị thiếu. "
            "Hãy kiểm tra lại hk_baseline.csv."
        )

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Kiểm tra nhãn
    unexpected_labels = set(y.unique()) - set(LABELS)

    if unexpected_labels:
        raise ValueError(
            f"Phát hiện nhãn không hợp lệ: {unexpected_labels}"
        )

    print("\nPhân phối nhãn:")
    print(y.value_counts())

    return X, y


# ============================================================
# 3. CHIA TRAIN VÀ TEST
# ============================================================

def split_data(X, y):
    print("\n" + "=" * 60)
    print("2. CHIA TRAIN VÀ TEST")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Số mẫu train: {len(X_train):,}")
    print(f"Số mẫu test:  {len(X_test):,}")

    print("\nPhân phối nhãn tập train:")
    print(y_train.value_counts(normalize=True).round(4))

    print("\nPhân phối nhãn tập test:")
    print(y_test.value_counts(normalize=True).round(4))

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. XÂY DỰNG PREPROCESSING
# ============================================================

def create_preprocessor(scale_numeric=True):
    if scale_numeric:
        numeric_transformer = StandardScaler()
    else:
        # Random Forest không yêu cầu chuẩn hóa dữ liệu số
        numeric_transformer = "passthrough"

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


# ============================================================
# 5. KHAI BÁO CÁC MÔ HÌNH
# ============================================================

def create_models():
    print("\n" + "=" * 60)
    print("3. KHAI BÁO MÔ HÌNH")
    print("=" * 60)

    logistic_regression = Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor(scale_numeric=True)
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    random_forest = Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor(scale_numeric=False)
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

    models = {
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest
    }

    for name in models:
        print(f"- {name}")

    return models


# ============================================================
# 6. HUẤN LUYỆN VÀ ĐÁNH GIÁ
# ============================================================

def evaluate_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test
):
    print("\n" + "=" * 60)
    print(f"4. HUẤN LUYỆN: {name}")
    print("=" * 60)

    # Huấn luyện
    model.fit(X_train, y_train)

    # Dự đoán
    y_pred = model.predict(X_test)

    # Tính các chỉ số
    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    # Classification Report
    report = classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=LABELS
    )

    print("Confusion Matrix:")
    print(cm)

    # Lưu báo cáo classification
    report_file = REPORT_DIR / (
        name.lower().replace(" ", "_")
        + "_classification_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(f"Model: {name}\n\n")
        f.write(report)

    # Vẽ Confusion Matrix
    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABELS
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=20,
        colorbar=False
    )

    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    fig.tight_layout()

    figure_file = FIGURE_DIR / (
        name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    fig.savefig(
        figure_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Lưu model
    model_file = MODEL_DIR / (
        name.lower().replace(" ", "_")
        + "_hk_baseline.joblib"
    )

    joblib.dump(model, model_file)

    print(f"\nĐã lưu model: {model_file}")
    print(f"Đã lưu confusion matrix: {figure_file}")

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Balanced_Accuracy": balanced_acc
    }


# ============================================================
# 7. SO SÁNH CÁC MÔ HÌNH
# ============================================================

def compare_models(results):
    print("\n" + "=" * 60)
    print("5. SO SÁNH KẾT QUẢ")
    print("=" * 60)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Macro_F1",
        ascending=False
    )

    print(results_df.to_string(index=False))

    output_file = REPORT_DIR / "model_comparison.csv"

    results_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nĐã lưu bảng so sánh: {output_file}")


# ============================================================
# 8. MAIN
# ============================================================

def main():
    # Tạo các thư mục cần thiết
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Đọc dữ liệu
    X, y = load_data()

    # Chia dữ liệu
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Khởi tạo mô hình
    models = create_models()

    # Huấn luyện và đánh giá
    results = []

    for name, model in models.items():
        result = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        results.append(result)

    # So sánh mô hình
    compare_models(results)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH HUẤN LUYỆN HK BASELINE")
    print("=" * 60)


if __name__ == "__main__":
    main()
