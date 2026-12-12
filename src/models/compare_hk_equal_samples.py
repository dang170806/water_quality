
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
    balanced_accuracy_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

REPORT_DIR = (
    PROJECT_DIR
    / "reports"
    / "hk_equal_samples"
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

SEEDS = [42, 52, 62, 72, 82]


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    print("=" * 60)
    print("1. ĐỌC VÀ CHIA DỮ LIỆU")
    print("=" * 60)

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

    old_data = df[
        (df["Year"] >= 1986)
        & (df["Year"] <= 2014)
    ].copy()

    recent_data = df[
        (df["Year"] >= 2015)
        & (df["Year"] <= 2019)
    ].copy()

    test_data = df[
        df["Year"] >= 2020
    ].copy()

    print("Dữ liệu cũ 1986-2014:", len(old_data))
    print("Dữ liệu gần đây 2015-2019:", len(recent_data))
    print("Dữ liệu test 2020-2024:", len(test_data))

    print("\nPhân bố nhãn dữ liệu cũ:")
    print(old_data[TARGET].value_counts())

    print("\nPhân bố nhãn dữ liệu gần đây:")
    print(recent_data[TARGET].value_counts())

    return old_data, recent_data, test_data


# ============================================================
# 3. XÁC ĐỊNH SỐ MẪU CÂN BẰNG
# ============================================================

def get_balanced_sample_size(old_data, recent_data):

    old_counts = old_data[TARGET].value_counts()
    recent_counts = recent_data[TARGET].value_counts()

    common_labels = sorted(
        set(old_counts.index) & set(recent_counts.index)
    )

    samples_per_class = {
        label: min(
            old_counts[label],
            recent_counts[label]
        )
        for label in common_labels
    }

    n_per_class = min(samples_per_class.values())

    print("\n" + "=" * 60)
    print("2. SỐ MẪU ĐƯỢC CHỌN")
    print("=" * 60)

    print("Số mẫu mỗi lớp:", n_per_class)
    print("Tổng số mẫu mỗi mô hình:", n_per_class * len(common_labels))

    print("\nCác lớp được sử dụng:")
    for label in common_labels:
        print(f"{label}: {n_per_class}")

    return common_labels, n_per_class


# ============================================================
# 4. LẤY MẪU CÙNG SỐ LƯỢNG VÀ TỶ LỆ LỚP
# ============================================================

def sample_equal_data(data, labels, n_per_class, seed):

    sampled_parts = []

    for label in labels:

        class_data = data[
            data[TARGET] == label
        ]

        sampled_class = class_data.sample(
            n=n_per_class,
            random_state=seed
        )

        sampled_parts.append(sampled_class)

    sampled_data = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    return sampled_data.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)


# ============================================================
# 5. BUILD MODEL
# ============================================================

def build_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                FEATURES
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
# 6. TRAIN AND EVALUATE
# ============================================================

def train_evaluate(
    model_name,
    train_data,
    test_data,
    seed
):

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

    predictions = model.predict(X_test)

    return {
        "Seed": seed,
        "Model": model_name,
        "Train_Samples": len(train_data),
        "Test_Samples": len(test_data),

        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Macro_F1": f1_score(
            y_test,
            predictions,
            average="macro"
        ),

        "Weighted_F1": f1_score(
            y_test,
            predictions,
            average="weighted"
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_test,
            predictions
        )
    }


# ============================================================
# 7. MAIN
# ============================================================

def main():

    old_data, recent_data, test_data = load_data()

    labels, n_per_class = get_balanced_sample_size(
        old_data,
        recent_data
    )

    results = []

    print("\n" + "=" * 60)
    print("3. CHẠY THÍ NGHIỆM 5 LẦN")
    print("=" * 60)

    for seed in SEEDS:

        print(f"\nRANDOM SEED: {seed}")

        old_sample = sample_equal_data(
            old_data,
            labels,
            n_per_class,
            seed
        )

        recent_sample = sample_equal_data(
            recent_data,
            labels,
            n_per_class,
            seed
        )

        result_old = train_evaluate(
            "Model_C_Old",
            old_sample,
            test_data,
            seed
        )

        result_recent = train_evaluate(
            "Model_D_Recent",
            recent_sample,
            test_data,
            seed
        )

        results.extend([
            result_old,
            result_recent
        ])

        print(
            f"Model C Macro F1: {result_old['Macro_F1']:.4f}"
        )

        print(
            f"Model D Macro F1: {result_recent['Macro_F1']:.4f}"
        )

    # Chi tiết từng lần chạy
    detail = pd.DataFrame(results)

    detail.to_csv(
        REPORT_DIR / "equal_sample_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Tổng hợp trung bình và độ lệch chuẩn
    metrics = [
        "Accuracy",
        "Macro_F1",
        "Weighted_F1",
        "Balanced_Accuracy"
    ]

    summary = detail.groupby("Model")[metrics].agg(
        ["mean", "std"]
    )

    summary.to_csv(
        REPORT_DIR / "equal_sample_summary.csv",
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("4. KẾT QUẢ TRUNG BÌNH 5 LẦN")
    print("=" * 60)

    print(summary.round(4))

    print("\nĐã lưu kết quả tại:")
    print(REPORT_DIR)


if __name__ == "__main__":
    main()
