from __future__ import annotations

"""
Recompute the three lexical indicators from text_lexical and regenerate RQ1.

This script is a targeted correction for an existing row-level feature file.
It preserves the previous values in *_old columns, then overwrites:
    average_word_length, lexical_density, rttr
and their z-standardized versions using text_lexical.

Default input/output paths assume this script is placed in the root of the
existing PyCharm project and the previous feature file is in output/.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm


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

DIMENSION = {
    "average_word_length": "Lexical complexity",
    "lexical_density": "Lexical complexity",
    "rttr": "Lexical complexity",
    "mean_sentence_length": "Syntactic complexity",
    "clauses_per_sentence": "Syntactic complexity",
    "flesch_reading_ease": "Readability",
    "new_dale_chall": "Readability",
    "polarity": "Sentiment",
    "absolute_polarity": "Sentiment",
    "subjectivity": "Sentiment",
}

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute lexical features from text_lexical and regenerate RQ1."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/monkeypox_row_level_features.csv"),
        help="Existing row-level feature CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/final_lexical_fix"),
        help="Directory for corrected data and RQ1 results.",
    )
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy English model name.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-process", type=int, default=1)
    parser.add_argument("--fdr-alpha", type=float, default=0.05)
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def lexical_features(doc) -> dict[str, float | int]:
    tokens = [token for token in doc if token.is_alpha and not token.is_space]
    n_tokens = len(tokens)
    if n_tokens == 0:
        return {
            "lexical_word_count": 0,
            "lexical_unique_word_count": 0,
            "lexical_content_word_count": 0,
            "lexical_alphabetic_character_count": 0,
            "average_word_length": np.nan,
            "lexical_density": np.nan,
            "rttr": np.nan,
        }

    unique_types = {token.text.lower() for token in tokens}
    content_count = sum(token.pos_ in CONTENT_POS for token in tokens)
    character_count = sum(len(token.text) for token in tokens)

    return {
        "lexical_word_count": n_tokens,
        "lexical_unique_word_count": len(unique_types),
        "lexical_content_word_count": content_count,
        "lexical_alphabetic_character_count": character_count,
        "average_word_length": character_count / n_tokens,
        "lexical_density": content_count / n_tokens,
        "rttr": len(unique_types) / math.sqrt(n_tokens),
    }


def group_stats(series: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "n": int(values.size),
        "mean": values.mean(),
        "sd": values.std(ddof=1),
        "median": values.median(),
        "q1": values.quantile(0.25),
        "q3": values.quantile(0.75),
    }


def make_rq1_table(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows: list[dict[str, float | int | str | bool]] = []

    for feature in FEATURES:
        misinformation = pd.to_numeric(
            df.loc[df["information_type"].eq(1), feature], errors="coerce"
        ).dropna()
        factual = pd.to_numeric(
            df.loc[df["information_type"].eq(0), feature], errors="coerce"
        ).dropna()

        mis = group_stats(misinformation)
        fac = group_stats(factual)

        if len(misinformation) and len(factual):
            test = mannwhitneyu(
                misinformation,
                factual,
                alternative="two-sided",
                method="auto",
            )
            u = float(test.statistic)
            raw_p = float(test.pvalue)
            rank_biserial = 2.0 * u / (len(misinformation) * len(factual)) - 1.0
        else:
            u = np.nan
            raw_p = np.nan
            rank_biserial = np.nan

        rows.append(
            {
                "dimension": DIMENSION[feature],
                "feature": feature,
                "misinformation_n": mis["n"],
                "misinformation_mean": mis["mean"],
                "misinformation_sd": mis["sd"],
                "misinformation_median": mis["median"],
                "misinformation_q1": mis["q1"],
                "misinformation_q3": mis["q3"],
                "factual_n": fac["n"],
                "factual_mean": fac["mean"],
                "factual_sd": fac["sd"],
                "factual_median": fac["median"],
                "factual_q1": fac["q1"],
                "factual_q3": fac["q3"],
                "mann_whitney_u": u,
                "raw_p": raw_p,
                "rank_biserial_r": rank_biserial,
            }
        )

    result = pd.DataFrame(rows)
    valid = result["raw_p"].notna()
    result["fdr_adjusted_p"] = np.nan
    result["fdr_reject"] = False
    if valid.any():
        reject, adjusted, _, _ = multipletests(
            result.loc[valid, "raw_p"].to_numpy(),
            alpha=alpha,
            method="fdr_bh",
        )
        result.loc[valid, "fdr_adjusted_p"] = adjusted
        result.loc[valid, "fdr_reject"] = reject

    return result


def build_paper_table(full: pd.DataFrame) -> pd.DataFrame:
    def p_text(value: float) -> str:
        if pd.isna(value):
            return ""
        return "<0.001" if value < 0.001 else f"{value:.3f}"

    return pd.DataFrame(
        {
            "Dimension": full["dimension"],
            "Linguistic feature": full["feature"].str.replace("_", " ").str.title(),
            "Misinformation, M (SD); Md [IQR]": full.apply(
                lambda row: (
                    f'{row["misinformation_mean"]:.3f} '
                    f'({row["misinformation_sd"]:.3f}); '
                    f'{row["misinformation_median"]:.3f} '
                    f'[{row["misinformation_q1"]:.3f}, {row["misinformation_q3"]:.3f}]'
                ),
                axis=1,
            ),
            "Factual information, M (SD); Md [IQR]": full.apply(
                lambda row: (
                    f'{row["factual_mean"]:.3f} '
                    f'({row["factual_sd"]:.3f}); '
                    f'{row["factual_median"]:.3f} '
                    f'[{row["factual_q1"]:.3f}, {row["factual_q3"]:.3f}]'
                ),
                axis=1,
            ),
            "Mann-Whitney U": full["mann_whitney_u"],
            "Raw p": full["raw_p"].map(p_text),
            "FDR-adjusted p": full["fdr_adjusted_p"].map(p_text),
            "Rank-biserial r": full["rank_biserial_r"],
        }
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, low_memory=False)
    require_columns(df, ["text_lexical", "information_type", *FEATURES])

    try:
        nlp = spacy.load(args.spacy_model, disable=["ner", "parser"])
    except OSError as error:
        raise RuntimeError(
            f"spaCy model '{args.spacy_model}' is not installed. Run: "
            f"python -m spacy download {args.spacy_model}"
        ) from error

    # Preserve the old syntax-derived values for audit/comparison.
    for feature in ("average_word_length", "lexical_density", "rttr"):
        old_name = f"{feature}_old_syntax_based"
        if old_name not in df.columns:
            df[old_name] = df[feature]
        old_z_name = f"z_{feature}_old_syntax_based"
        if f"z_{feature}" in df.columns and old_z_name not in df.columns:
            df[old_z_name] = df[f"z_{feature}"]

    lexical_texts = df["text_lexical"].fillna("").astype(str).tolist()
    docs = nlp.pipe(
        lexical_texts,
        batch_size=args.batch_size,
        n_process=args.n_process,
    )

    feature_rows = [
        lexical_features(doc)
        for doc in tqdm(docs, total=len(df), desc="Recomputing lexical features")
    ]
    lexical_df = pd.DataFrame(feature_rows, index=df.index)

    for column in lexical_df.columns:
        df[column] = lexical_df[column]

    # Re-standardize only the three corrected lexical indicators.
    for feature in ("average_word_length", "lexical_density", "rttr"):
        series = pd.to_numeric(df[feature], errors="coerce")
        sd = series.std(ddof=1)
        if pd.isna(sd) or sd == 0:
            raise ValueError(f"Cannot standardize {feature}: standard deviation is zero/missing.")
        df[f"z_{feature}"] = (series - series.mean()) / sd

    # Length-adjusted robustness models should now use the final lexical token count.
    df["log_word_count"] = np.log1p(df["lexical_word_count"])

    corrected_path = args.output_dir / "monkeypox_row_level_features_lexical_corrected.csv"
    df.to_csv(corrected_path, index=False, encoding="utf-8-sig")

    rq1_full = make_rq1_table(df, alpha=args.fdr_alpha)
    rq1_paper = build_paper_table(rq1_full)

    comparison_rows = []
    for feature in ("average_word_length", "lexical_density", "rttr"):
        old = pd.to_numeric(df[f"{feature}_old_syntax_based"], errors="coerce")
        new = pd.to_numeric(df[feature], errors="coerce")
        valid = old.notna() & new.notna()
        comparison_rows.append(
            {
                "feature": feature,
                "valid_n": int(valid.sum()),
                "records_changed": int((~np.isclose(old[valid], new[valid], rtol=1e-12, atol=1e-12)).sum()),
                "percent_changed": float((~np.isclose(old[valid], new[valid], rtol=1e-12, atol=1e-12)).mean() * 100),
                "old_mean": old[valid].mean(),
                "new_mean": new[valid].mean(),
                "mean_absolute_change": (new[valid] - old[valid]).abs().mean(),
                "old_new_correlation": old[valid].corr(new[valid]),
            }
        )
    comparison = pd.DataFrame(comparison_rows)

    rq1_full.to_csv(
        args.output_dir / "rq1_full_statistics_lexical_corrected.csv",
        index=False,
        encoding="utf-8-sig",
    )
    rq1_paper.to_csv(
        args.output_dir / "table_rq1_linguistic_differences_lexical_corrected.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison.to_csv(
        args.output_dir / "lexical_old_new_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with pd.ExcelWriter(
        args.output_dir / "RQ1_lexical_corrected_results.xlsx",
        engine="openpyxl",
    ) as writer:
        rq1_paper.to_excel(writer, sheet_name="RQ1_Paper_Table", index=False)
        rq1_full.to_excel(writer, sheet_name="RQ1_Full_Statistics", index=False)
        comparison.to_excel(writer, sheet_name="Old_New_Comparison", index=False)

    print("\nCompleted successfully.")
    print(f"Corrected row-level data: {corrected_path}")
    print(
        "RQ1 paper table: "
        f"{args.output_dir / 'table_rq1_linguistic_differences_lexical_corrected.csv'}"
    )
    print("\nOld-versus-new lexical feature audit:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
