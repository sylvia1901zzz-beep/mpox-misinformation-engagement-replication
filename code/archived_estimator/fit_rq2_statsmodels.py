from __future__ import annotations

"""
Rerun the RQ2 negative-binomial models after correcting the lexical features.

The script estimates:
- Model 2: adjusted information-type difference for each outcome;
- Model 3: information type + one standardized feature;
- Model 4: information type * one standardized feature.

Model 4 is the direct test of RQ2. BH-FDR correction is applied across the ten
linguistic features separately within each diffusion outcome.
"""

import argparse
import math
import signal
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests


FEATURES = [
    "average_word_length",
    "lexical_density",
    "rttr",
    "mean_sentence_length",
    "clauses_per_sentence",
    "flesch_reading_ease",
    "new_dale_chall",
    "polarity",
    "absolute_polarity",
    "subjectivity",
]
OUTCOMES = ["retweet_count", "like_count", "reply_count"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rerun RQ2 after lexical correction.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "inputs/analysis.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/archived_estimator"),
    )
    parser.add_argument(
        "--old-results",
        type=Path,
        default=None,
        help="Optional previous rq2_core_models_exact.csv for old/new comparison.",
    )
    parser.add_argument(
        "--run-robustness",
        action="store_true",
        help="Also run length- and platform-adjusted Model 4 specifications.",
    )
    parser.add_argument("--timeout-seconds", type=int, default=45)
    return parser.parse_args()


def truthy(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y"})


HAS_ALARM = hasattr(signal, "SIGALRM")


def alarm_handler(signum, frame):
    raise TimeoutError("Model fitting exceeded the time limit.")


def start_alarm(seconds: int) -> None:
    # SIGALRM is unavailable on Windows. In that case the model is fitted
    # without a hard timeout, which keeps the script Windows-compatible.
    if HAS_ALARM and seconds > 0:
        signal.alarm(seconds)


def cancel_alarm() -> None:
    if HAS_ALARM:
        signal.alarm(0)


def linear_combination(params, covariance, terms: dict[str, float]):
    estimate = sum(params[name] * weight for name, weight in terms.items())
    variance = sum(
        weight_a * weight_b * covariance.loc[name_a, name_b]
        for name_a, weight_a in terms.items()
        for name_b, weight_b in terms.items()
    )
    standard_error = math.sqrt(max(float(variance), 0.0))
    z_value = estimate / standard_error if standard_error > 0 else np.nan
    p_value = 2 * norm.sf(abs(z_value)) if np.isfinite(z_value) else np.nan
    critical = 1.959963984540054
    return {
        "coef": estimate,
        "se": standard_error,
        "p": p_value,
        "ci_low": estimate - critical * standard_error,
        "ci_high": estimate + critical * standard_error,
        "irr": math.exp(estimate),
        "irr_ci_low": math.exp(estimate - critical * standard_error),
        "irr_ci_high": math.exp(estimate + critical * standard_error),
    }


def prepare_start(formula: str, data: pd.DataFrame, outcome: str):
    poisson = smf.glm(formula, data, family=sm.families.Poisson()).fit()
    mu = np.maximum(poisson.mu, 1e-12)
    y = data[outcome].to_numpy()
    auxiliary = ((y - mu) ** 2 - y) / mu
    alpha = max(float(sm.OLS(auxiliary, mu[:, None]).fit().params[0]), 1e-5)
    glm_nb = smf.glm(
        formula,
        data,
        family=sm.families.NegativeBinomial(alpha=alpha),
    ).fit()
    start = np.r_[glm_nb.params.to_numpy(), alpha]
    return start, alpha


def fit_nb2(
    formula: str,
    data: pd.DataFrame,
    outcome: str,
    cluster_column: str,
    timeout_seconds: int,
):
    start, alpha_start = prepare_start(formula, data, outcome)
    start_alarm(timeout_seconds)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.negativebinomial(
                formula,
                data,
                loglike_method="nb2",
            ).fit(
                start_params=start,
                method="lbfgs",
                maxiter=150,
                disp=0,
                cov_type="cluster",
                cov_kwds={"groups": data[cluster_column]},
            )
        cancel_alarm()
        if not model.mle_retvals.get("converged", False):
            raise RuntimeError("NB2 did not converge")
        return model, "MLE_NB2", float(model.params["alpha"])
    except Exception:
        cancel_alarm()
        # Transparent fallback. Any fallback row is flagged and should be reviewed.
        model = smf.glm(
            formula,
            data,
            family=sm.families.NegativeBinomial(alpha=alpha_start),
        ).fit(
            cov_type="cluster",
            cov_kwds={"groups": data[cluster_column]},
        )
        return model, "GLM_NB2_fallback", alpha_start


def prepare_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = [
        "information_type",
        "created_at",
        "user created at",
        "user is verified",
        "log_followers",
        "exact_text_cluster_id",
        *OUTCOMES,
        *[f"z_{feature}" for feature in FEATURES],
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df["user_created_at_dt"] = pd.to_datetime(
        df["user created at"], errors="coerce", utc=True
    )
    account_age_years = (
        (df["created_at"] - df["user_created_at_dt"]).dt.total_seconds()
        / (365.25 * 86400)
    )
    account_age_years = account_age_years.where(account_age_years >= 0)
    df["z_account_age"] = (
        account_age_years - account_age_years.mean()
    ) / account_age_years.std(ddof=1)
    df["post_date"] = df["created_at"].dt.strftime("%Y-%m-%d")
    df["verified"] = truthy(df["user is verified"]).astype(int)
    df["information_type"] = pd.to_numeric(
        df["information_type"], errors="coerce"
    ).astype(float)

    for outcome in OUTCOMES:
        df[outcome] = pd.to_numeric(df[outcome], errors="coerce")
    return df


def complete_case_data(df: pd.DataFrame, formula_columns: list[str]) -> pd.DataFrame:
    subset = df.dropna(subset=formula_columns).copy()
    if len(subset) == 0:
        raise ValueError("The complete-case sample is empty.")
    return subset


def fit_model2(df, outcome, controls, cluster, timeout):
    columns = [outcome, "information_type", "log_followers", "z_account_age", "verified", "post_date", cluster]
    data = complete_case_data(df, columns)
    formula = f"{outcome} ~ information_type + {controls}"
    model, estimator, alpha = fit_nb2(formula, data, outcome, cluster, timeout)
    params, covariance = model.params, model.cov_params()
    effect = linear_combination(params, covariance, {"information_type": 1.0})
    return {
        "outcome": outcome,
        "n": len(data),
        "estimator": estimator,
        "alpha_nb2": alpha,
        "aic": getattr(model, "aic", np.nan),
        "type_coef": effect["coef"],
        "type_se": effect["se"],
        "type_p": effect["p"],
        "type_irr": effect["irr"],
        "type_ci_low": effect["irr_ci_low"],
        "type_ci_high": effect["irr_ci_high"],
    }


def fit_model3(df, outcome, feature, controls, cluster, timeout):
    z_feature = f"z_{feature}"
    columns = [outcome, "information_type", z_feature, "log_followers", "z_account_age", "verified", "post_date", cluster]
    data = complete_case_data(df, columns)
    formula = f"{outcome} ~ information_type + {z_feature} + {controls}"
    model, estimator, alpha = fit_nb2(formula, data, outcome, cluster, timeout)
    params, covariance = model.params, model.cov_params()
    effect = linear_combination(params, covariance, {z_feature: 1.0})
    return {
        "outcome": outcome,
        "feature": feature,
        "n": len(data),
        "estimator": estimator,
        "alpha_nb2": alpha,
        "aic": getattr(model, "aic", np.nan),
        "feature_coef": effect["coef"],
        "feature_se": effect["se"],
        "feature_p": effect["p"],
        "feature_irr": effect["irr"],
        "feature_ci_low": effect["irr_ci_low"],
        "feature_ci_high": effect["irr_ci_high"],
    }


def fit_model4(df, outcome, feature, controls, cluster, timeout, specification):
    z_feature = f"z_{feature}"
    required_controls = ["log_followers", "z_account_age", "verified", "post_date"]
    if "log_word_count" in controls:
        required_controls.append("log_word_count")
    for column in ("has_url", "hashtag_count", "mention_count"):
        if column in controls:
            required_controls.append(column)

    columns = [outcome, "information_type", z_feature, cluster, *required_controls]
    data = complete_case_data(df, columns)
    formula = f"{outcome} ~ information_type * {z_feature} + {controls}"
    model, estimator, alpha = fit_nb2(formula, data, outcome, cluster, timeout)
    params, covariance = model.params, model.cov_params()

    interaction_name = f"information_type:{z_feature}"
    factual = linear_combination(params, covariance, {z_feature: 1.0})
    misinformation = linear_combination(
        params,
        covariance,
        {z_feature: 1.0, interaction_name: 1.0},
    )
    interaction = linear_combination(
        params,
        covariance,
        {interaction_name: 1.0},
    )

    return {
        "specification": specification,
        "outcome": outcome,
        "feature": feature,
        "n": len(data),
        "estimator": estimator,
        "alpha_nb2": alpha,
        "aic": getattr(model, "aic", np.nan),
        "factual_coef": factual["coef"],
        "factual_se": factual["se"],
        "factual_p": factual["p"],
        "factual_irr": factual["irr"],
        "factual_ci_low": factual["irr_ci_low"],
        "factual_ci_high": factual["irr_ci_high"],
        "misinformation_coef": misinformation["coef"],
        "misinformation_se": misinformation["se"],
        "misinformation_p": misinformation["p"],
        "misinformation_irr": misinformation["irr"],
        "misinformation_ci_low": misinformation["irr_ci_low"],
        "misinformation_ci_high": misinformation["irr_ci_high"],
        "interaction_coef": interaction["coef"],
        "interaction_se": interaction["se"],
        "interaction_p": interaction["p"],
        "interaction_irr": interaction["irr"],
        "interaction_ci_low": interaction["irr_ci_low"],
        "interaction_ci_high": interaction["irr_ci_high"],
    }


def apply_fdr(result: pd.DataFrame, p_column: str, output_column: str) -> pd.DataFrame:
    result = result.copy()
    result[output_column] = np.nan
    groups = ["outcome", "specification"] if "specification" in result else ["outcome"]
    for _, indices in result.groupby(groups).groups.items():
        p_values = result.loc[indices, p_column].to_numpy()
        valid = np.isfinite(p_values)
        if valid.any():
            adjusted = multipletests(p_values[valid], method="fdr_bh")[1]
            valid_indices = np.asarray(list(indices))[valid]
            result.loc[valid_indices, output_column] = adjusted
    return result


def key_interactions_table(model4: pd.DataFrame) -> pd.DataFrame:
    keys = pd.DataFrame(
        [
            ("retweet_count", "average_word_length"),
            ("retweet_count", "flesch_reading_ease"),
            ("like_count", "average_word_length"),
        ],
        columns=["outcome", "feature"],
    )
    result = keys.merge(model4, on=["outcome", "feature"], how="left")
    result["fdr_significant"] = result["interaction_p_fdr"] < 0.05
    result["direction_pattern"] = result.apply(
        lambda row: (
            "opposite directions"
            if np.sign(row["factual_coef"]) != np.sign(row["misinformation_coef"])
            else "same direction"
        ),
        axis=1,
    )
    return result


def compare_old_new(new: pd.DataFrame, old_path: Path | None) -> pd.DataFrame | None:
    if old_path is None or not old_path.exists():
        return None
    old = pd.read_csv(old_path, low_memory=False)
    columns = [
        "outcome",
        "feature",
        "factual_irr",
        "misinformation_irr",
        "interaction_irr",
        "interaction_p_fdr",
    ]
    old = old[columns].rename(columns={column: f"old_{column}" for column in columns if column not in {"outcome", "feature"}})
    new_subset = new[columns].rename(columns={column: f"new_{column}" for column in columns if column not in {"outcome", "feature"}})
    comparison = old.merge(new_subset, on=["outcome", "feature"], how="outer")
    comparison["interaction_direction_stable"] = (
        np.sign(np.log(comparison["old_interaction_irr"]))
        == np.sign(np.log(comparison["new_interaction_irr"]))
    )
    comparison["fdr_conclusion_stable"] = (
        (comparison["old_interaction_p_fdr"] < 0.05)
        == (comparison["new_interaction_p_fdr"] < 0.05)
    )
    return comparison


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if HAS_ALARM:
        signal.signal(signal.SIGALRM, alarm_handler)

    df = prepare_data(args.data)
    cluster = "exact_text_cluster_id"
    core_controls = "log_followers + z_account_age + verified + C(post_date)"

    model2_rows = []
    for outcome in OUTCOMES:
        print(f"Model 2: {outcome}", flush=True)
        model2_rows.append(
            fit_model2(df, outcome, core_controls, cluster, args.timeout_seconds)
        )
    model2 = pd.DataFrame(model2_rows)
    model2["type_p_fdr"] = multipletests(model2["type_p"], method="fdr_bh")[1]

    model3_rows = []
    model4_rows = []
    for outcome in OUTCOMES:
        for feature in FEATURES:
            print(f"Model 3: {outcome} ~ {feature}", flush=True)
            model3_rows.append(
                fit_model3(
                    df,
                    outcome,
                    feature,
                    core_controls,
                    cluster,
                    args.timeout_seconds,
                )
            )
            print(f"Model 4: {outcome} ~ Type * {feature}", flush=True)
            model4_rows.append(
                fit_model4(
                    df,
                    outcome,
                    feature,
                    core_controls,
                    cluster,
                    args.timeout_seconds,
                    "Core",
                )
            )

    model3 = apply_fdr(pd.DataFrame(model3_rows), "feature_p", "feature_p_fdr")
    model4 = apply_fdr(pd.DataFrame(model4_rows), "interaction_p", "interaction_p_fdr")
    model4 = apply_fdr(model4, "factual_p", "factual_p_fdr")
    model4 = apply_fdr(model4, "misinformation_p", "misinformation_p_fdr")

    model2.to_csv(args.output_dir / "rq2_model2_lexical_corrected.csv", index=False, encoding="utf-8-sig")
    model3.to_csv(args.output_dir / "rq2_model3_lexical_corrected.csv", index=False, encoding="utf-8-sig")
    model4.to_csv(args.output_dir / "rq2_model4_lexical_corrected.csv", index=False, encoding="utf-8-sig")

    key = key_interactions_table(model4)
    key.to_csv(args.output_dir / "key_interactions_after_lexical_fix.csv", index=False, encoding="utf-8-sig")

    comparison = compare_old_new(model4, args.old_results)
    if comparison is not None:
        comparison.to_csv(args.output_dir / "rq2_old_new_comparison.csv", index=False, encoding="utf-8-sig")

    robustness = None
    if args.run_robustness:
        specifications = {
            "Length_adjusted": core_controls + " + log_word_count",
            "Platform_adjusted": (
                core_controls
                + " + log_word_count + has_url + hashtag_count + mention_count"
            ),
        }
        robustness_rows = []
        for specification, controls in specifications.items():
            for outcome in OUTCOMES:
                for feature in FEATURES:
                    print(
                        f"{specification}: {outcome} ~ Type * {feature}",
                        flush=True,
                    )
                    robustness_rows.append(
                        fit_model4(
                            df,
                            outcome,
                            feature,
                            controls,
                            cluster,
                            args.timeout_seconds,
                            specification,
                        )
                    )
        robustness = pd.DataFrame(robustness_rows)
        robustness = apply_fdr(
            robustness,
            "interaction_p",
            "interaction_p_fdr",
        )
        robustness.to_csv(
            args.output_dir / "rq2_robustness_lexical_corrected.csv",
            index=False,
            encoding="utf-8-sig",
        )

    with pd.ExcelWriter(
        args.output_dir / "RQ2_lexical_corrected_results.xlsx",
        engine="openpyxl",
    ) as writer:
        model2.to_excel(writer, sheet_name="Model2_Type_Differences", index=False)
        model3.to_excel(writer, sheet_name="Model3_Common_Assoc", index=False)
        model4.to_excel(writer, sheet_name="Model4_Interactions", index=False)
        key.to_excel(writer, sheet_name="Key_Interaction_Check", index=False)
        if comparison is not None:
            comparison.to_excel(writer, sheet_name="Old_New_Comparison", index=False)
        if robustness is not None:
            robustness.to_excel(writer, sheet_name="Robustness", index=False)

    print("\nRQ2 rerun completed.")
    print("\nSelected interactions:")
    display_columns = [
        "outcome",
        "feature",
        "factual_irr",
        "misinformation_irr",
        "interaction_irr",
        "interaction_p_fdr",
        "fdr_significant",
        "direction_pattern",
    ]
    print(key[display_columns].to_string(index=False))
    print(f"\nOutputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
