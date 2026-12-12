
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(exist_ok=True, parents=True)
FIGURE_DIR.mkdir(exist_ok=True, parents=True)



def load_csv(path):
    return pd.read_csv(path, low_memory=False)


def safe_name(name):
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "")
    )


def analyze_missing(df, name):

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": df.isna().mean() * 100,
        "non_missing": df.notna().sum()
    })

    missing = missing.sort_values(
        "missing_percent",
        ascending=False
    )

    print(f"\nMissing analysis: {name}")
    print(missing.to_string())

    missing.to_csv(
        REPORT_DIR / f"{name}_missing.csv",
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        x=missing["missing_percent"].values,
        y=missing.index,
        color="steelblue"
    )

    plt.title(f"Missing Values - {name}")
    plt.xlabel("Missing Percentage (%)")
    plt.ylabel("Features")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{name}_missing.png",
        dpi=150
    )

    plt.close()


def analyze_numeric(df, name):

    numeric = df.select_dtypes(
        include=np.number
    )

    if numeric.empty:
        return

    # Descriptive statistics
    stats = numeric.describe().T

    stats["median"] = numeric.median()
    stats["skewness"] = numeric.skew()
    stats["missing_count"] = numeric.isna().sum()

    stats.to_csv(
        REPORT_DIR / f"{name}_statistics.csv",
        encoding="utf-8-sig"
    )

    print(f"\nStatistics: {name}")
    print(stats.round(3).to_string())

    # Histogram
    for col in numeric.columns:

        values = numeric[col].dropna()

        if values.empty:
            continue

        plt.figure(figsize=(8, 4))

        sns.histplot(
            values,
            kde=(values.nunique() > 10)
        )

        plt.title(f"Distribution: {col}")
        plt.xlabel(col)
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR /
            f"{name}_{safe_name(col)}_hist.png",
            dpi=120
        )

        plt.close()

def analyze_outliers(df, name):

    numeric = df.select_dtypes(
        include=np.number
    )

    results = []

    for col in numeric.columns:

        values = numeric[col].dropna()

        if len(values) < 4 or values.nunique() < 2:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = (
            (values < lower) |
            (values > upper)
        )

        count = int(outliers.sum())

        results.append({
            "feature": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_percent": count / len(values) * 100
        })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return

    result_df = result_df.sort_values(
        "outlier_percent",
        ascending=False
    )

    result_df.to_csv(
        REPORT_DIR / f"{name}_outliers.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nOutlier analysis: {name}")
    print(result_df.round(3).to_string(index=False))


def analyze_correlation(df, name):

    numeric = df.select_dtypes(
        include=np.number
    )

    # Remove constant columns
    numeric = numeric.loc[
        :, numeric.nunique(dropna=True) > 1
    ]

    if numeric.shape[1] < 2:
        return

    # Spearman correlation
    corr = numeric.corr(
        method="spearman"
    )

    corr.to_csv(
        REPORT_DIR / f"{name}_correlation.csv",
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=(len(corr.columns) <= 12),
        fmt=".2f"
    )

    plt.title(f"Spearman Correlation - {name}")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{name}_correlation.png",
        dpi=150
    )

    plt.close()

    print(f"\nCorrelation matrix saved: {name}")


def analyze_labels(df, name):

    candidates = [
        "label",
        "label3",
        "Evaluation_Label"
    ]

    for target in candidates:

        if target not in df.columns:
            continue

        counts = df[target].value_counts(
            dropna=False
        )

        print(f"\nLabel distribution: {name}")
        print(counts)

        counts.to_csv(
            REPORT_DIR /
            f"{name}_{target}_distribution.csv",
            encoding="utf-8-sig"
        )

        plt.figure(figsize=(8, 5))

        sns.countplot(
            data=df,
            x=target,
            order=counts.index
        )

        plt.title(f"Label Distribution - {name}")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR /
            f"{name}_{target}_distribution.png",
            dpi=150
        )

        plt.close()


def run_eda(file_path):

    name = file_path.stem

    print("\n" + "=" * 60)
    print("Analyzing:", name)
    print("=" * 60)

    df = load_csv(file_path)

    print("Shape:", df.shape)

    analyze_missing(df, name)
    analyze_numeric(df, name)
    analyze_outliers(df, name)
    analyze_correlation(df, name)
    analyze_labels(df, name)

    print("Completed:", name)


def main():
    file_path = RAW_DIR / "hk/HK-dataset-final.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {file_path}"
        )

    run_eda(file_path)


if __name__ == "__main__":
    main()
