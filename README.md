# Mpox misinformation and engagement on X

Replication code for *Distinguishing linguistic differences from engagement associations: Evidence from mpox misinformation on X* (manuscript v1.1).

The study compares ten linguistic indicators across 3,033 posts and examines their associations with retweets, likes and replies. This repository contains the analysis scripts and aggregate results. **It does not contain individual posts or account records.**

## Quick start

Use Python 3.12 (tested with 3.12.16). Run the commands below from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py --public
```

**Without restricted inputs**, this checks the archived multiple-testing corrections, Table 4 adjusted IRRs, the consistency of the Figure 2 data with Table S2, and the S14 agreement matrix. It produces `results/aggregate_checks.json` and both figures in `results/figures/`. It does not refit models.

**With authorized inputs**, follow [Data access](docs/DATA_ACCESS.md) and then choose one command:

| Command | Scope |
|---|---|
| `python run_all.py` | RQ1–RQ3, diagnostics, full and larger-pipeline sensitivity checks, aggregate checks and plots |
| `python run_all.py --skip-larger` | As above, excluding the larger-pipeline analysis |
| `python run_all.py --audit-only` | Archive checks, selective recalculations, diagnostics and plots; no full refit |

The driver writes to `results/`. Use a fresh output directory for each run. See [Validation](validation/README.md) for numerical differences, including the S8 simulation and S13 bootstrap intervals. The original standalone raw-text preprocessing script is unavailable. The source CSV alone cannot regenerate the full analysis. The [measurement guide](docs/FEATURE_EXTRACTION.md) covers the separate, optional extraction steps.

## Repository structure

| Directory | Contents |
|---|---|
| `code/` | Statistical analyses, input checks and validation scripts |
| `feature_extraction/` | Linguistic measurement scripts, including the L2SCA interface |
| `figures/` | Plotting scripts and Figure 2 data |
| `reference/submission_tables/` | Ten aggregate CSV files used for validation: Table 4, Table S2, seven sections of Table S13 and the Table S14 agreement matrix |
| `reference/archived_inputs/` | Historical aggregate estimates for the selective recalculation only |
| `reference/` | Reference estimates used to evaluate independent refits |
| `validation/` | Numerical comparison reports from the statistical rerun |
| `inputs/` | Local restricted files; only the instructions belong in Git |

The table references below identify the analyses in the manuscript. Only the tables required by the validation scripts are included in `reference/submission_tables/`. The public checks use Table 4, Table S2 and the Table S14 matrix. The seven Table S13 files are used to check the sensitivity analysis after refitting with authorized inputs.

## Analysis definitions and reproducibility map

- Information type: 1 = source misinformation; 0 = source good information (operationally called factual information). Exclude category 9 and one explicit RT; N=3,033. Zero engagement counts remain valid. Quote tweets are descriptive only.
- RQ1: ten Mann–Whitney U tests, rank-biserial correlations and 3,000 within-category percentile bootstrap resamples (seed 20260705); BH across the ten indicators. The archive records sample SD for z scores.
- RQ1 adjustment: raw-unit HC3 OLS, BH within each ten-feature model; account/post variables, archived word count, exploratory source flags; six restricted-sample specifications report raw p values. RTTR uses lexical alphabetic word count, while C/S length-only uses archived word count. Length B-spline has four degrees of freedom, interacts with information type, and standardizes over the pooled observed lengths.
- RQ2: NB2 models estimate count associations with account age, log(1 + followers), verification, and posting-date dummies. Common slopes and interactions are modeled one feature at a time, primary retweets and exploratory likes/replies. Core q families per outcome contain ten common and ten interaction tests, separately; conditional slopes are also corrected separately in the archival outputs. Supplemental length controls use log(1 + lexical word count); platform adjustment adds the URL, hashtag and mention indicators. The three adjusted information-type comparisons form one family. Cluster-robust covariance uses normalized text (2,397 clusters); sensitivity uses the account proxy (2,266 clusters). The account proxy is not a verified user ID. The 10,000-draw count-scale simulation uses the recorded outcome-specific seeds.
- RQ3: one-step linearized cluster bootstrap (5,000 draws, seed 20260704); separately modeled conditional indirect associations, not causal effects or additive components of the adjusted difference. Intervals are bias-corrected. Two-sided empirical p values use a plus-one correction. Families: retweet primary 12, retweet supplementary 8, like 20, reply 20. Account-cluster sensitivity retains the primary 12. Inherited variable names such as `nie` are code labels for statistical conditional indirect associations, not identification of causal mediation.
- S13: archived larger spaCy lexical density substituted while keeping all other final model inputs fixed; refit complete FDR families. S14: exact agreement and Cohen's kappa from aggregate matrix; the subjective manual judgments themselves are not simulated.

| Manuscript / tables | Run / reference |
|---|---|
| Table 1 and S5 | `code/check_raw_sample.py`, `code/check_preprocessing.py`, `code/run_diagnostics.py` |
| Table 2 | `feature_extraction/`, reference definitions |
| Table 3 and Figure 1 | `code/rq1_linguistic_differences.py`, `figures/plot_figure_1.py` |
| Table 4, S1, S8, appendix quote counts | `code/rq2_engagement_models.py` |
| Table 5, S3, S10–S11 | `code/rq2_engagement_models.py` |
| S6–S7 and C/S length-only | `code/check_archive.py` |
| S9 RTTR | `code/run_diagnostics.py` |
| S2, S4, S12 and Figure 2 | `code/rq3_conditional_indirect.py`, `figures/plot_figure_2.py` |
| S13 | `code/rq1_pipeline_sensitivity.py`, variant runs of RQ2/RQ3, archived extraction script |
| S14 | `code/run_diagnostics.py`, `reference/submission_tables/S14_matrix.csv` |

Figure 1 is a recreated statistical forest plot (not an assertion of layout-identical reproduction); Figure 2 plotting uses the final rounded submission table and original plotting layout. See the full-precision estimates in `reference/`.

## Archived estimator option

For the optional statsmodels RQ2 estimation path, install `requirements-estimator.txt` in a separate environment. This adaptation separates FDR families by outcome and specification and excludes quote inference.

```sh
python code/archived_estimator/fit_rq2_statsmodels.py --data inputs/analysis.csv --output-dir results/archived_estimator --run-robustness
python code/archived_estimator/predict_counts.py
```

These two archived-estimator entry points were not executed in the preparation environment because statsmodels was unavailable. Review convergence / fallback flags. The primary verified fresh statistical driver uses the inherited SciPy NB2 likelihood and joint-score sandwich instead.

## Data citation and access

Crone, S. (2022). *Monkeypox misinformation: Twitter dataset*. Kaggle. https://www.kaggle.com/datasets/stephencrone/monkeypox

See [data access and exclusions](docs/DATA_ACCESS.md). Third-party software and data remain subject to their respective terms.
