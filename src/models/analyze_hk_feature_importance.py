
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path


# ============================================================
# 1. ĐƯỜNG DẪN
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_DIR
    / "models"
    / "saved"
    / "random_forest_hk_baseline.joblib"
)

REPORT_DIR = PROJECT_DIR / "reports" / "hk_baseline"
FIGURE_DIR = REPORT_DIR / "figures"

OUTPUT_FILE = REPORT_DIR / "feature_importance.csv"
FIGURE_FILE = FIGURE_DIR / "feature_importance.png"


# ============================================================
# 2. ĐỌC MODEL
# ============================================================

def load_model():
    print("=" * 60)
    print("1. ĐỌC RANDOM FOREST MODEL")
    print("=" * 60)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {MODEL_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    print("Đã tải Random Forest thành công.")

    return model


# ============================================================
# 3. LẤY FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model):
    print("\n" + "=" * 60)
    print("2. PHÂN TÍCH FEATURE IMPORTANCE")
    print("=" * 60)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    importance_values = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    print("\nXếp hạng feature:")
    print(importance_df.to_string(index=False))

    return importance_df


# ============================================================
# 4. LƯU BẢNG KẾT QUẢ
# ============================================================

def save_results(importance_df):
    importance_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nĐã lưu bảng: {OUTPUT_FILE}")


# ============================================================
# 5. VẼ BIỂU ĐỒ
# ============================================================

def plot_feature_importance(importance_df):
    plot_df = importance_df.sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_df["Feature"],
        plot_df["Importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title("Random Forest - Feature Importance")

    plt.tight_layout()

    plt.savefig(
        FIGURE_FILE,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Đã lưu biểu đồ: {FIGURE_FILE}")


# ============================================================
# 6. MAIN
# ============================================================

def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()

    importance_df = get_feature_importance(model)

    save_results(importance_df)

    plot_feature_importance(importance_df)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH PHÂN TÍCH FEATURE IMPORTANCE")
    print("=" * 60)


if __name__ == "__main__":
    main()
