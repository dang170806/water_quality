
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import ks_2samp


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk/HK-dataset-final.csv"

REPORT_DIR = PROJECT_DIR / "reports" / "hk_temporal_drift"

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

TARGET = "Evaluation_Label"
DATE_COLUMN = "Dates"
CUTOFF_YEAR = 2020


def calculate_psi(reference, current, bins=10):

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        return np.nan

    # Tạo các khoảng dựa trên phân vị của TRAIN
    _, edges = pd.qcut(
        reference,
        q=bins,
        retbins=True,
        duplicates="drop"
    )

    edges = np.unique(edges)

    # Mở rộng hai đầu để chứa mọi giá trị
    edges[0] = -np.inf
    edges[-1] = np.inf

    if len(edges) < 2:
        return np.nan

    ref_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True
    )

    cur_bins = pd.cut(
        current,
        bins=edges,
        include_lowest=True
    )

    categories = ref_bins.cat.categories

    ref_pct = (
        ref_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .values
    )

    cur_pct = (
        cur_bins.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
        .values
    )

    # Tránh log(0)
    epsilon = 0.0001

    ref_pct = np.maximum(ref_pct, epsilon)
    cur_pct = np.maximum(cur_pct, epsilon)

    psi = np.sum(
        (cur_pct - ref_pct)
        * np.log(cur_pct / ref_pct)
    )

    return float(psi)


def load_data():

    print("=" * 60)
    print("1. ĐỌC DỮ LIỆU")
    print("=" * 60)

    columns = FEATURES + [TARGET, DATE_COLUMN]

    df = pd.read_csv(DATA_FILE)
    df = df[columns].copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce"
    )

    df = df.dropna().copy()

    df["Year"] = df[DATE_COLUMN].dt.year

    print(f"Số dòng: {len(df):,}")

    train = df[df["Year"] < CUTOFF_YEAR].copy()
    test = df[df["Year"] >= CUTOFF_YEAR].copy()

    print(f"Train: {len(train):,}")
    print(f"Test: {len(test):,}")

    return train, test


def analyze_feature_drift(train, test):

    print("\n" + "=" * 60)
    print("2. FEATURE DRIFT THEO TỪNG NĂM")
    print("=" * 60)

    records = []

    for year in sorted(test["Year"].unique()):

        year_data = test[test["Year"] == year]

        for feature in FEATURES:

            reference = train[feature]
            current = year_data[feature]

            ks_result = ks_2samp(
                reference,
                current
            )

            psi = calculate_psi(
                reference,
                current
            )

            records.append({
                "Year": year,
                "Feature": feature,
                "KS_Statistic": ks_result.statistic,
                "KS_P_Value": ks_result.pvalue,
                "PSI": psi
            })

    result = pd.DataFrame(records)

    result = result.sort_values(
        ["Year", "PSI"],
        ascending=[True, False]
    )

    print(
        result.round(5).to_string(index=False)
    )

    result.to_csv(
        REPORT_DIR / "feature_drift_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def analyze_label_drift(train, test):

    print("\n" + "=" * 60)
    print("3. LABEL DRIFT THEO TỪNG NĂM")
    print("=" * 60)

    train_distribution = (
        train[TARGET].value_counts(normalize=True)
    )

    records = []

    for year in sorted(test["Year"].unique()):

        year_data = test[test["Year"] == year]

        year_distribution = (
            year_data[TARGET].value_counts(normalize=True)
        )

        all_labels = sorted(
            set(train_distribution.index)
            | set(year_distribution.index)
        )

        epsilon = 0.0001

        psi = 0

        for label in all_labels:

            ref_pct = max(
                train_distribution.get(label, 0),
                epsilon
            )

            current_pct = max(
                year_distribution.get(label, 0),
                epsilon
            )

            psi += (
                (current_pct - ref_pct)
                * np.log(current_pct / ref_pct)
            )

        records.append({
            "Year": year,
            "Samples": len(year_data),
            "Label_PSI": psi
        })

    result = pd.DataFrame(records)

    print(result.round(5).to_string(index=False))

    result.to_csv(
        REPORT_DIR / "label_drift_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train, test = load_data()

    analyze_feature_drift(train, test)

    analyze_label_drift(train, test)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH DRIFT METRICS")
    print("=" * 60)


if __name__ == "__main__":
    main()
