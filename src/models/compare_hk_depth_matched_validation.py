"""Compare old and recent HK training eras with matched label/Depth samples.

The experiment uses three temporal validation folds ending in 2019. The
2020-2024 period is deliberately excluded. Samples are matched in every
Evaluation_Label x Depth cell, then balanced to the same number per class.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk" / "HK-dataset-final.csv"
REPORT_DIR = PROJECT_DIR / "reports" / "hk_depth_matched_validation"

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
    "5-day Biochemical Oxygen Demand (mg/L)",
]
DEPTH = "Depth"
TARGET = "Evaluation_Label"
DATE = "Dates"
STATION = "Station"
SEEDS = [42, 52, 62, 72, 82, 92, 102, 112, 122, 132]
BOOTSTRAP_REPLICATES = 1000

FOLDS = [
    {
        "Fold": "validate_2010_2012",
        "Old_Start": 1986,
        "Old_End": 1994,
        "Recent_Start": 1995,
        "Recent_End": 2009,
        "Validation_Start": 2010,
        "Validation_End": 2012,
    },
    {
        "Fold": "validate_2015_2017",
        "Old_Start": 1986,
        "Old_End": 2004,
        "Recent_Start": 2005,
        "Recent_End": 2014,
        "Validation_Start": 2015,
        "Validation_End": 2017,
    },
    {
        "Fold": "validate_2018_2019",
        "Old_Start": 1986,
        "Old_End": 2007,
        "Recent_Start": 2008,
        "Recent_End": 2017,
        "Validation_Start": 2018,
        "Validation_End": 2019,
    },
]


def read_data() -> pd.DataFrame:
    columns = FEATURES + [DEPTH, TARGET, DATE, STATION]
    data = pd.read_csv(DATA_FILE, usecols=columns)
    data[DATE] = pd.to_datetime(data[DATE], errors="coerce")
    data = data.dropna(subset=columns).copy()
    data["Year"] = data[DATE].dt.year
    return data


def shared_cell_allocations(old: pd.DataFrame, recent: pd.DataFrame) -> dict[tuple[str, str], int]:
    """Return the largest equal-per-class allocation feasible in both eras."""
    labels = sorted(set(old[TARGET]) & set(recent[TARGET]))
    depths = sorted(set(old[DEPTH]) | set(recent[DEPTH]))
    old_counts = pd.crosstab(old[TARGET], old[DEPTH]).reindex(index=labels, columns=depths, fill_value=0)
    recent_counts = pd.crosstab(recent[TARGET], recent[DEPTH]).reindex(index=labels, columns=depths, fill_value=0)
    shared_capacity = np.minimum(old_counts, recent_counts)
    n_per_class = int(shared_capacity.sum(axis=1).min())

    allocations: dict[tuple[str, str], int] = {}
    for label in labels:
        capacities = shared_capacity.loc[label].astype(int)
        total_capacity = int(capacities.sum())
        exact = capacities.to_numpy(dtype=float) * n_per_class / total_capacity
        counts = np.floor(exact).astype(int)
        remainder = n_per_class - int(counts.sum())
        order = np.argsort(-(exact - counts))
        for i in order:
            if remainder == 0:
                break
            if counts[i] < capacities.iloc[i]:
                counts[i] += 1
                remainder -= 1
        if remainder:
            raise RuntimeError(f"Could not allocate {remainder} samples for class {label!r}.")
        for depth, count in zip(depths, counts):
            allocations[(label, depth)] = int(count)
    return allocations


def sample_matched(
    data: pd.DataFrame,
    allocations: dict[tuple[str, str], int],
    seed: int,
    fold_index: int,
) -> pd.DataFrame:
    parts = []
    ordered_cells = sorted(allocations)
    for cell_index, (label, depth) in enumerate(ordered_cells):
        count = allocations[(label, depth)]
        if count == 0:
            continue
        cell = data[(data[TARGET] == label) & (data[DEPTH] == depth)]
        cell_seed = seed + fold_index * 10000 + cell_index * 101
        parts.append(cell.sample(n=count, random_state=cell_seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_model() -> Pipeline:
    transformer = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", FEATURES),
            ("depth", OneHotEncoder(handle_unknown="ignore"), [DEPTH]),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", transformer),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted_F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def station_bootstrap_delta(
    y_true: np.ndarray,
    labels: list[str],
    stations: np.ndarray,
    predictions_old: list[np.ndarray],
    predictions_recent: list[np.ndarray],
    seed: int,
) -> dict[str, float]:
    unique_stations = pd.unique(stations)
    station_codes, _ = pd.factorize(stations, sort=False)
    class_to_index = {label: i for i, label in enumerate(labels)}
    true_codes = np.fromiter((class_to_index[label] for label in y_true), dtype=int, count=len(y_true))
    n_stations = len(unique_stations)

    def station_confusions(prediction: np.ndarray) -> np.ndarray:
        pred_codes = np.fromiter((class_to_index[label] for label in prediction), dtype=int, count=len(prediction))
        matrices = np.zeros((n_stations, len(labels), len(labels)), dtype=np.int64)
        np.add.at(matrices, (station_codes, true_codes, pred_codes), 1)
        return matrices

    old_confusions = np.stack([station_confusions(pred) for pred in predictions_old])
    recent_confusions = np.stack([station_confusions(pred) for pred in predictions_recent])
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(n_stations, np.full(n_stations, 1 / n_stations), size=BOOTSTRAP_REPLICATES)
    old_boot = np.einsum("bs,ksij->bkij", multiplicities, old_confusions, optimize=True)
    recent_boot = np.einsum("bs,ksij->bkij", multiplicities, recent_confusions, optimize=True)

    def macro_f1(confusions: np.ndarray) -> np.ndarray:
        diagonal = np.diagonal(confusions, axis1=2, axis2=3)
        denominator = confusions.sum(axis=3) + confusions.sum(axis=2)
        class_f1 = np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float), where=denominator > 0)
        return class_f1.mean(axis=2)

    deltas = np.mean(macro_f1(recent_boot) - macro_f1(old_boot), axis=1)
    return {
        "Delta_Macro_F1_Bootstrap_Lower_95": float(np.quantile(deltas, 0.025)),
        "Delta_Macro_F1_Bootstrap_Upper_95": float(np.quantile(deltas, 0.975)),
    }


def run_fold(data: pd.DataFrame, fold: dict[str, int | str], fold_index: int):
    old = data[data["Year"].between(fold["Old_Start"], fold["Old_End"])].copy()
    recent = data[data["Year"].between(fold["Recent_Start"], fold["Recent_End"])].copy()
    validation = data[data["Year"].between(fold["Validation_Start"], fold["Validation_End"])].copy()
    if old.empty or recent.empty or validation.empty:
        raise ValueError(f"Empty data window for {fold['Fold']}.")

    allocations = shared_cell_allocations(old, recent)
    classes = sorted(set(old[TARGET]) & set(recent[TARGET]))
    class_sample_sizes = {
        label: sum(count for (cell_label, _), count in allocations.items() if cell_label == label)
        for label in classes
    }
    if len(set(class_sample_sizes.values())) != 1:
        raise RuntimeError(f"Matched class totals are not equal: {class_sample_sizes}")
    n_per_class = next(iter(class_sample_sizes.values()))
    y_validation = validation[TARGET].to_numpy()
    x_validation = validation[FEATURES + [DEPTH]]

    details = []
    predictions_old = []
    predictions_recent = []
    for seed in SEEDS:
        old_sample = sample_matched(old, allocations, seed, fold_index)
        recent_sample = sample_matched(recent, allocations, seed, fold_index)
        for cohort_name, train_sample, prediction_store in [
            ("Old", old_sample, predictions_old),
            ("Recent", recent_sample, predictions_recent),
        ]:
            model = build_model()
            model.fit(train_sample[FEATURES + [DEPTH]], train_sample[TARGET])
            prediction = model.predict(x_validation)
            prediction_store.append(prediction)
            details.append(
                {
                    "Fold": fold["Fold"],
                    "Seed": seed,
                    "Cohort": cohort_name,
                    "Train_Start": fold["Old_Start"] if cohort_name == "Old" else fold["Recent_Start"],
                    "Train_End": fold["Old_End"] if cohort_name == "Old" else fold["Recent_End"],
                    "Train_Samples": len(train_sample),
                    "Samples_Per_Class": n_per_class,
                    "Validation_Samples": len(validation),
                    "Validation_Stations": validation[STATION].nunique(),
                    **metrics(validation[TARGET], prediction),
                }
            )

    allocation_rows = [
        {"Fold": fold["Fold"], TARGET: label, DEPTH: depth, "Matched_Samples_Per_Cohort": count}
        for (label, depth), count in allocations.items()
    ]
    # Paired, station-cluster bootstrap on validation predictions. This interval
    # reflects validation-station resampling conditional on the fixed folds and
    # the ten sampled training sets; it is not an interval over future years.
    ci = station_bootstrap_delta(
        y_validation,
        classes,
        validation[STATION].to_numpy(),
        predictions_old,
        predictions_recent,
        seed=fold_index + 31415,
    )
    detail_df = pd.DataFrame(details)
    old_f1 = detail_df[detail_df["Cohort"] == "Old"]["Macro_F1"].to_numpy()
    recent_f1 = detail_df[detail_df["Cohort"] == "Recent"]["Macro_F1"].to_numpy()
    summary = {
        "Fold": fold["Fold"],
        "Old_Train_Period": f"{fold['Old_Start']}-{fold['Old_End']}",
        "Recent_Train_Period": f"{fold['Recent_Start']}-{fold['Recent_End']}",
        "Validation_Period": f"{fold['Validation_Start']}-{fold['Validation_End']}",
        "Samples_Per_Class": n_per_class,
        "Train_Samples_Per_Cohort": n_per_class * len(classes),
        "Validation_Samples": len(validation),
        "Validation_Stations": validation[STATION].nunique(),
        "Old_Macro_F1_Mean": float(old_f1.mean()),
        "Old_Macro_F1_Std_Training_Samples": float(old_f1.std(ddof=1)),
        "Recent_Macro_F1_Mean": float(recent_f1.mean()),
        "Recent_Macro_F1_Std_Training_Samples": float(recent_f1.std(ddof=1)),
        "Recent_Minus_Old_Macro_F1_Mean": float((recent_f1 - old_f1).mean()),
        **ci,
    }
    return detail_df, pd.DataFrame(allocation_rows), summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = read_data()
    all_details = []
    all_allocations = []
    summaries = []
    for index, fold in enumerate(FOLDS):
        print(f"Running {fold['Fold']} ...", flush=True)
        detail, allocation, summary = run_fold(data, fold, index)
        all_details.append(detail)
        all_allocations.append(allocation)
        summaries.append(summary)
        print(
            f"  n/class={summary['Samples_Per_Class']:,}; "
            f"old Macro F1={summary['Old_Macro_F1_Mean']:.4f}; "
            f"recent Macro F1={summary['Recent_Macro_F1_Mean']:.4f}; "
            f"difference={summary['Recent_Minus_Old_Macro_F1_Mean']:+.4f}"
        )

    pd.concat(all_details, ignore_index=True).to_csv(REPORT_DIR / "depth_matched_validation_details.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_allocations, ignore_index=True).to_csv(REPORT_DIR / "depth_matched_sample_allocations.csv", index=False, encoding="utf-8-sig")
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(REPORT_DIR / "depth_matched_validation_summary.csv", index=False, encoding="utf-8-sig")
    print("\nSummary:")
    print(summary_frame[["Fold", "Samples_Per_Class", "Validation_Samples", "Old_Macro_F1_Mean", "Recent_Macro_F1_Mean", "Recent_Minus_Old_Macro_F1_Mean", "Delta_Macro_F1_Bootstrap_Lower_95", "Delta_Macro_F1_Bootstrap_Upper_95"]].round(4).to_string(index=False))
    print(f"\nSaved results under: {REPORT_DIR}")


if __name__ == "__main__":
    main()
