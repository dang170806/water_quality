"""Audit Depth balance in the existing HK equal-sample experiment.

This is a read-only analysis of the source data. It reproduces the original
class-only sampling seeds for composition diagnostics, but does not train a
model or overwrite the original experiment reports.
"""

from pathlib import Path
import sys

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_DIR / "data" / "raw" / "hk" / "HK-dataset-final.csv"
REPORT_DIR = PROJECT_DIR / "reports" / "hk_equal_samples"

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
TARGET = "Evaluation_Label"
DEPTH = "Depth"
DATE = "Dates"
SEEDS = [42, 52, 62, 72, 82]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    columns = FEATURES + [DEPTH, TARGET, DATE]
    frame = pd.read_csv(DATA_FILE, usecols=columns)
    frame[DATE] = pd.to_datetime(frame[DATE], errors="coerce")
    frame = frame.dropna(subset=columns).copy()
    frame["Year"] = frame[DATE].dt.year

    cohorts = {
        "Old_1986_2014": frame[frame["Year"].between(1986, 2014)].copy(),
        "Recent_2015_2019": frame[frame["Year"].between(2015, 2019)].copy(),
    }
    labels = sorted(set.intersection(*(set(d[TARGET].unique()) for d in cohorts.values())))
    n_per_class = min(
        int(data[TARGET].value_counts().reindex(labels).min())
        for data in cohorts.values()
    )

    cohort_rows = []
    class_depth_rows = []
    sample_rows = []
    balance_rows = []

    for cohort_name, data in cohorts.items():
        depth_counts = data[DEPTH].value_counts(dropna=False)
        for depth, count in depth_counts.items():
            cohort_rows.append({
                "Cohort": cohort_name,
                "Samples": len(data),
                "Depth": depth,
                "Count": int(count),
                "Proportion": count / len(data),
            })
        table = data.groupby([TARGET, DEPTH], observed=True).size().rename("Count").reset_index()
        table["Cohort"] = cohort_name
        table["Class_Total"] = table[TARGET].map(data[TARGET].value_counts())
        table["Depth_Proportion_Within_Class"] = table["Count"] / table["Class_Total"]
        class_depth_rows.extend(table.to_dict("records"))

    for seed in SEEDS:
        sampled = {}
        for cohort_name, data in cohorts.items():
            parts = []
            for label in labels:
                part = data[data[TARGET] == label].sample(n=n_per_class, random_state=seed)
                parts.append(part)
            sampled[cohort_name] = pd.concat(parts, ignore_index=True)

            for label in labels:
                class_sample = sampled[cohort_name].query("`Evaluation_Label` == @label")
                counts = class_sample[DEPTH].value_counts()
                for depth in sorted(set(data[DEPTH].unique())):
                    sample_rows.append({
                        "Seed": seed,
                        "Cohort": cohort_name,
                        TARGET: label,
                        DEPTH: depth,
                        "Count": int(counts.get(depth, 0)),
                        "Class_Sample_Size": len(class_sample),
                        "Depth_Proportion_Within_Class": counts.get(depth, 0) / len(class_sample),
                    })

        old = sampled["Old_1986_2014"]
        recent = sampled["Recent_2015_2019"]
        for label in labels:
            a = old.loc[old[TARGET] == label, DEPTH].value_counts(normalize=True)
            b = recent.loc[recent[TARGET] == label, DEPTH].value_counts(normalize=True)
            depth_names = sorted(set(old[DEPTH].unique()) | set(recent[DEPTH].unique()))
            diffs = [(a.get(depth, 0.0) - b.get(depth, 0.0)) for depth in depth_names]
            balance_rows.append({
                "Seed": seed,
                TARGET: label,
                "N_Per_Class_Per_Cohort": n_per_class,
                "Depth_Total_Variation_Distance": 0.5 * sum(abs(x) for x in diffs),
                "Max_Absolute_Depth_Proportion_Difference": max(abs(x) for x in diffs),
            })

    pd.DataFrame(cohort_rows).to_csv(REPORT_DIR / "depth_cohort_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(class_depth_rows).to_csv(REPORT_DIR / "depth_by_class_cohort.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sample_rows).to_csv(REPORT_DIR / "depth_original_sample_composition.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(balance_rows).to_csv(REPORT_DIR / "depth_original_sample_balance.csv", index=False, encoding="utf-8-sig")

    print(f"Old samples: {len(cohorts['Old_1986_2014']):,}; recent samples: {len(cohorts['Recent_2015_2019']):,}")
    print(f"Reproduced original sampling: {n_per_class:,} per class, seeds={SEEDS}")
    print("\nCohort Depth proportions:")
    print(pd.DataFrame(cohort_rows).pivot(index="Depth", columns="Cohort", values="Proportion").round(5))
    print("\nOriginal sampled composition balance, TV distance (0=identical):")
    print(pd.DataFrame(balance_rows).groupby(TARGET)["Depth_Total_Variation_Distance"].agg(["mean", "std", "max"]).round(5))
    print(f"\nAudit files saved under: {REPORT_DIR}")


if __name__ == "__main__":
    main()
