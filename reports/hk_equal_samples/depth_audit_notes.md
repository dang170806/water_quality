# Equal-sample Depth audit

## Scope

This audit checks whether the existing class-only equal-sample procedure also
matched `Depth`. It uses the original HK dataset and reproduces the five saved
sampling seeds for composition diagnostics. It does not fit or tune a model and
does not change the original equal-sample result files.

Run it from the project root with:

```powershell
.\venv\Scripts\python.exe src/models/audit_hk_equal_sample_depth.py
```

## Findings

The source cohorts have 68,256 usable rows for 1986–2014 and 14,414 for
2015–2019. Their marginal `Depth` proportions are close:

| Depth | 1986–2014 | 2015–2019 |
|---|---:|---:|
| Bottom Water | 33.58% | 33.84% |
| Middle Water | 31.25% | 30.78% |
| Surface Water | 35.17% | 35.38% |

Within each target class, the cohort proportions also differ by only a few
percentage points. However, the existing script samples each class without
stratifying by `Depth`, so the resulting 1,687-row class samples do not match
exactly. Across the five reproduced seeds, the mean total variation distance
between the two cohorts' within-class `Depth` distributions ranged from 0.017
to 0.027, depending on class; the largest class/seed distance was about 0.035.
This means up to 3.5% of a class's probability mass would need to move among
depth categories to make that pair of samples identical.

## Interpretation

The original comparison is balanced on target counts, and the source cohorts
are already similar in `Depth`. Therefore, `Depth` imbalance is unlikely to be
the sole explanation for the reported recent-window advantage, but it remains
an uncontrolled sampling difference. The five seeds measure variation from
training-set resampling under the fixed test set and fixed forest seed. They do
not provide independent test-set replications or a population-level confidence
interval. The existing 2020–2024 results should be treated as exploratory
because that final period has already been evaluated repeatedly.

## Next verification

For a follow-up, sample equal counts within each `Evaluation_Label × Depth`
stratum for both training cohorts. Choose shared cell counts feasible in both
cohorts, and report how many rows are retained in each cell. Run this as a
fixed-protocol stability analysis on rolling validation periods ending before
2020; keep 2020–2024 out of model selection. Report paired per-seed differences
and clearly label intervals as variation across training samples, unless
uncertainty is also estimated over validation observations. The follow-up
should change only sample composition, keep model settings fixed, and make no
causal claim about the benefit of newer measurements.

## Audit outputs

- `depth_cohort_distribution.csv`: marginal depth counts and proportions.
- `depth_by_class_cohort.csv`: class-by-depth counts and within-class shares.
- `depth_original_sample_composition.csv`: reproduced sample cell counts.
- `depth_original_sample_balance.csv`: per-class distance between sampled
  cohort depth distributions.
