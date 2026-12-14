from __future__ import annotations

"""
One-click linguistic-feature extraction and RQ1 table generation.

Put one cleaned CSV or Excel file in the input/ folder, then run this script.
The script:
1. detects the input file and required columns;
2. filters the analytical sample;
3. extracts linguistic features;
4. produces a row-level feature dataset;
5. produces a paper-ready RQ1 comparison table;
6. creates quality-control and variable-definition sheets.

This script prepares variables for RQ2/RQ3, but it intentionally does not run
negative-binomial regression or mediation analysis. Those models require a
separately locked control-variable specification and model diagnostics.
"""

import argparse
import json
import logging
import math
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import spacy
import textstat
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from textblob import TextBlob
from tqdm import tqdm

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "config.json"
DEFAULT_INPUT_DIR = PROJECT_DIR / "input"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"

FEATURE_META = {
    "average_word_length": {
        "dimension": "Lexical complexity",
        "construct": "Surface word complexity",
        "definition": "Mean number of alphabetic characters per valid alphabetic word token.",
        "role": "Primary",
    },
    "lexical_density": {
        "dimension": "Lexical complexity",
        "construct": "Lexical density",
        "definition": "Content-word tokens (NOUN, PROPN, VERB, ADJ, ADV) divided by valid alphabetic tokens.",
        "role": "Primary",
    },
    "rttr": {
        "dimension": "Lexical complexity",
        "construct": "Lexical diversity",
        "definition": "Number of unique lowercase surface word types divided by the square root of word tokens.",
        "role": "RQ1 primary; RQ2/RQ3 supplementary",
    },
    "mean_sentence_length": {
        "dimension": "Syntactic complexity",
        "construct": "Sentence length",
        "definition": "Valid alphabetic word tokens divided by valid sentence segments.",
        "role": "RQ1 primary; RQ2/RQ3 supplementary",
    },
    "clauses_per_sentence": {
        "dimension": "Syntactic complexity",
        "construct": "Clausal complexity",
        "definition": "Finite-clause count divided by valid sentence count.",
        "role": "Primary; manual validation required",
    },
    "flesch_reading_ease": {
        "dimension": "Readability",
        "construct": "Reading ease",
        "definition": "Flesch Reading Ease; higher values indicate greater surface reading ease.",
        "role": "Primary",
    },
    "new_dale_chall": {
        "dimension": "Readability",
        "construct": "Reading difficulty",
        "definition": "New Dale-Chall readability score; higher values indicate greater surface difficulty.",
        "role": "Robustness analysis",
    },
    "polarity": {
        "dimension": "Sentiment",
        "construct": "Sentiment direction",
        "definition": "TextBlob polarity score ranging from -1 (negative) to 1 (positive).",
        "role": "Primary",
    },
    "absolute_polarity": {
        "dimension": "Sentiment",
        "construct": "Sentiment strength",
        "definition": "Absolute value of polarity; distance from neutral irrespective of direction.",
        "role": "Alternative model",
    },
    "subjectivity": {
        "dimension": "Sentiment",
        "construct": "Subjective expression",
        "definition": "TextBlob subjectivity score ranging from 0 to 1.",
        "role": "Primary",
    },
}

DEFAULT_CONFIG = {
    "input_filename": None,
    "excel_sheet_name": 0,
    "label_column": None,
    "label_candidates": [
        "information_type",
        "ternary_class",
        "label",
        "class",
        "veracity",
    ],
    "misinformation_values": [1, "1", "misinformation", "fake", "false"],
    "factual_values": [0, "0", "factual", "factual information", "good information", "good_information", "real", "true"],
    "analysis_keep_column": None,
    "analysis_keep_candidates": [
        "analysis_keep_preliminary",
        "analysis_keep",
        "keep",
    ],
    "language_keep_candidates": [
        "language_keep_prelim",
        "language_keep",
    ],
    "text_raw_column": None,
    "text_raw_candidates": [
        "text_raw",
        "text",
        "tweet_text",
        "tweet",
        "content",
    ],
    "text_lexical_column": None,
    "text_lexical_candidates": ["text_lexical"],
    "text_syntax_column": None,
    "text_syntax_candidates": ["text_syntax"],
    "text_sentiment_column": None,
    "text_sentiment_candidates": ["text_sentiment"],
    "id_columns_to_keep": [
        "number",
        "tweet_id",
        "record_id",
        "created_at",
        "user_id",
    ],
    "metadata_columns_to_keep": [
        "retweet_count",
        "like_count",
        "reply_count",
        "quote_count",
        "followers count",
        "followers_count",
        "following count",
        "following_count",
        "user is verified",
        "verified",
        "user created at",
        "account_created_at",
        "has_url",
        "url_count",
        "mention_count",
        "hashtag_count",
        "emoji_count",
        "exact_text_cluster_id",
        "exact_text_frequency",
    ],
    "spacy_model": "en_core_web_sm",
    "batch_size": 64,
    "n_process": 1,
    "fdr_alpha": 0.05,
    "include_raw_text_in_output": True,
}


URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|_URL_)", flags=re.I)
MENTION_RE = re.compile(r"@\w+", flags=re.UNICODE)
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
PLACEHOLDER_RE = re.compile(r"<(?:USER|URL|HASHTAG)>", flags=re.I)
EMOJI_PLACEHOLDER_RE = re.compile(r"<EMOJI_([^>]+)>", flags=re.I)
CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "analysis_run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_config(path: Path) -> dict[str, Any]:
    config = DEFAULT_CONFIG.copy()
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            user_config = json.load(file)
        config.update(user_config)
    return config


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).replace("\ufeff", "").strip() for column in df.columns]
    return df


def find_input_file(input_dir: Path, configured_name: str | None) -> Path:
    if configured_name:
        path = input_dir / configured_name
        if not path.exists():
            raise FileNotFoundError(f"Configured input file does not exist: {path}")
        return path

    candidates = []
    for pattern in ("*.csv", "*.xlsx", "*.xls"):
        candidates.extend(input_dir.glob(pattern))
    candidates = [path for path in candidates if not path.name.startswith("~$")]

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"No CSV/XLSX file found in {input_dir}. Put exactly one data file there."
        )
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise RuntimeError(
            f"More than one input file was found: {names}. "
            "Keep one file or set input_filename in config.json."
        )
    return candidates[0]


def read_csv_robust(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as error:
            last_error = error
    raise RuntimeError(f"Unable to decode CSV file: {path}") from last_error


def read_input(path: Path, sheet_name: Any) -> pd.DataFrame:
    logging.info("Reading input file: %s", path)
    if path.suffix.lower() == ".csv":
        df = read_csv_robust(path)
    else:
        df = pd.read_excel(path, sheet_name=sheet_name)
    return normalize_column_names(df)


def resolve_column(
    df: pd.DataFrame,
    explicit: str | None,
    candidates: Iterable[str],
    required: bool,
    purpose: str,
) -> str | None:
    if explicit:
        if explicit not in df.columns:
            raise KeyError(f"Configured {purpose} column is missing: {explicit}")
        return explicit

    lower_map = {str(column).lower(): str(column) for column in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        match = lower_map.get(candidate.lower())
        if match:
            return match

    if required:
        raise KeyError(
            f"Could not detect {purpose} column. Available columns: {list(df.columns)}"
        )
    return None


def truthy_mask(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y", "keep"}) | series.eq(1) | series.eq(True)


def normalize_label_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip().lower()


def build_information_type(
    series: pd.Series,
    misinformation_values: list[Any],
    factual_values: list[Any],
) -> pd.Series:
    misinformation_set = {normalize_label_value(value) for value in misinformation_values}
    factual_set = {normalize_label_value(value) for value in factual_values}

    def map_value(value: Any) -> float:
        normalized = normalize_label_value(value)
        if normalized in misinformation_set:
            return 1.0
        if normalized in factual_set:
            return 0.0
        return np.nan

    return series.map(map_value)


def split_hashtag(value: str) -> str:
    value = value.replace("_", " ")
    value = CAMEL_RE.sub(" ", value)
    return value


def make_text_versions(raw_text: Any) -> tuple[str, str, str]:
    text = unicodedata.normalize("NFKC", "" if pd.isna(raw_text) else str(raw_text))
    syntax = URL_RE.sub(" ", text)
    syntax = MENTION_RE.sub(" ", syntax)
    syntax = HASHTAG_RE.sub(lambda match: " " + split_hashtag(match.group(1)) + " ", syntax)
    syntax = re.sub(r"\s+", " ", syntax).strip()

    lexical = re.sub(r"[^A-Za-z0-9'’\-\s]", " ", syntax)
    lexical = re.sub(r"\s+", " ", lexical).strip().lower()

    sentiment = URL_RE.sub(" <URL> ", text)
    sentiment = MENTION_RE.sub(" <USER> ", sentiment)
    sentiment = HASHTAG_RE.sub(
        lambda match: " <HASHTAG> " + split_hashtag(match.group(1)) + " ",
        sentiment,
    )
    sentiment = re.sub(r"\s+", " ", sentiment).strip()
    return lexical, syntax, sentiment


def sentiment_ready(text: Any) -> str:
    value = "" if pd.isna(text) else str(text)
    value = PLACEHOLDER_RE.sub(" ", value)
    value = EMOJI_PLACEHOLDER_RE.sub(
        lambda match: " " + match.group(1).replace("_", " ") + " ",
        value,
    )
    return re.sub(r"\s+", " ", value).strip()


def valid_tokens(doc) -> list:
    return [token for token in doc if token.is_alpha and not token.is_space]


def valid_sentences(doc) -> list:
    sentences = []
    for sentence in doc.sents:
        if any(token.is_alpha for token in sentence):
            sentences.append(sentence)
    return sentences


def count_finite_clauses(doc) -> int:
    """
    Operational finite-clause count.

    A finite clause is represented by a finite VERB/AUX token. The finite tags
    VBD, VBP, VBZ and MD are used as a transparent fallback. If a sentence has
    no finite token but its root is an imperative base-form verb, one clause is
    counted. This rule requires manual validation before publication.
    """
    finite_tags = {"VBD", "VBP", "VBZ", "MD"}
    total = 0

    for sentence in valid_sentences(doc):
        finite_tokens = []
        for token in sentence:
            is_finite_morph = "Fin" in token.morph.get("VerbForm")
            is_finite_tag = token.tag_ in finite_tags
            if token.pos_ in {"VERB", "AUX"} and (is_finite_morph or is_finite_tag):
                finite_tokens.append(token)

        if finite_tokens:
            total += len(finite_tokens)
            continue

        roots = [
            token for token in sentence
            if token.dep_ == "ROOT" and token.pos_ == "VERB" and token.tag_ == "VB"
        ]
        if roots:
            total += 1

    return total


def extract_features_from_doc(doc, syntax_text: str, sentiment_text: str) -> dict[str, Any]:
    tokens = valid_tokens(doc)
    sentences = valid_sentences(doc)

    word_count = len(tokens)
    unique_word_count = len({token.lower_ for token in tokens})
    alphabetic_character_count = sum(len(token.text) for token in tokens)

    content_pos = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
    content_word_count = sum(1 for token in tokens if token.pos_ in content_pos)

    sentence_count = len(sentences)
    finite_clause_count = count_finite_clauses(doc)

    average_word_length = (
        alphabetic_character_count / word_count if word_count else np.nan
    )
    lexical_density = (
        content_word_count / word_count if word_count else np.nan
    )
    rttr = (
        unique_word_count / math.sqrt(word_count) if word_count else np.nan
    )
    mean_sentence_length = (
        word_count / sentence_count if sentence_count else np.nan
    )
    clauses_per_sentence = (
        finite_clause_count / sentence_count if sentence_count else np.nan
    )

    if word_count and sentence_count:
        try:
            flesch = float(textstat.flesch_reading_ease(syntax_text))
        except Exception:
            flesch = np.nan
        try:
            dale_chall = float(textstat.dale_chall_readability_score(syntax_text))
        except Exception:
            dale_chall = np.nan
    else:
        flesch = np.nan
        dale_chall = np.nan

    try:
        sentiment = TextBlob(sentiment_ready(sentiment_text)).sentiment
        polarity = float(sentiment.polarity)
        subjectivity = float(sentiment.subjectivity)
    except Exception:
        polarity = np.nan
        subjectivity = np.nan

    return {
        "word_count": word_count,
        "unique_word_count": unique_word_count,
        "content_word_count": content_word_count,
        "sentence_count": sentence_count,
        "finite_clause_count": finite_clause_count,
        "alphabetic_character_count": alphabetic_character_count,
        "average_word_length": average_word_length,
        "lexical_density": lexical_density,
        "rttr": rttr,
        "mean_sentence_length": mean_sentence_length,
        "clauses_per_sentence": clauses_per_sentence,
        "flesch_reading_ease": flesch,
        "new_dale_chall": dale_chall,
        "polarity": polarity,
        "absolute_polarity": abs(polarity) if not np.isnan(polarity) else np.nan,
        "subjectivity": subjectivity,
    }


def standardize_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for feature in FEATURE_META:
        series = pd.to_numeric(df[feature], errors="coerce")
        sd = series.std(ddof=1)
        if pd.notna(sd) and sd > 0:
            df[f"z_{feature}"] = (series - series.mean()) / sd
        else:
            df[f"z_{feature}"] = np.nan
    return df


def formatted_p(value: float) -> str:
    if pd.isna(value):
        return ""
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def significance_stars(value: float) -> str:
    if pd.isna(value):
        return ""
    if value < 0.001:
        return "***"
    if value < 0.01:
        return "**"
    if value < 0.05:
        return "*"
    return ""


def group_stats(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "n": int(values.size),
        "mean": float(values.mean()) if values.size else np.nan,
        "sd": float(values.std(ddof=1)) if values.size > 1 else np.nan,
        "median": float(values.median()) if values.size else np.nan,
        "q1": float(values.quantile(0.25)) if values.size else np.nan,
        "q3": float(values.quantile(0.75)) if values.size else np.nan,
        "min": float(values.min()) if values.size else np.nan,
        "max": float(values.max()) if values.size else np.nan,
    }


def make_rq1_table(df: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    full_rows = []

    for feature, meta in FEATURE_META.items():
        misinformation = pd.to_numeric(
            df.loc[df["information_type"].eq(1), feature], errors="coerce"
        ).dropna()
        factual = pd.to_numeric(
            df.loc[df["information_type"].eq(0), feature], errors="coerce"
        ).dropna()

        mis_stats = group_stats(misinformation)
        factual_stats = group_stats(factual)

        if len(misinformation) and len(factual):
            test = mannwhitneyu(
                misinformation,
                factual,
                alternative="two-sided",
                method="auto",
            )
            u_statistic = float(test.statistic)
            p_value = float(test.pvalue)
            rank_biserial = (
                2.0 * u_statistic / (len(misinformation) * len(factual)) - 1.0
            )
        else:
            u_statistic = np.nan
            p_value = np.nan
            rank_biserial = np.nan

        full_rows.append({
            "dimension": meta["dimension"],
            "feature": feature,
            "misinformation_n": mis_stats["n"],
            "misinformation_mean": mis_stats["mean"],
            "misinformation_sd": mis_stats["sd"],
            "misinformation_median": mis_stats["median"],
            "misinformation_q1": mis_stats["q1"],
            "misinformation_q3": mis_stats["q3"],
            "factual_n": factual_stats["n"],
            "factual_mean": factual_stats["mean"],
            "factual_sd": factual_stats["sd"],
            "factual_median": factual_stats["median"],
            "factual_q1": factual_stats["q1"],
            "factual_q3": factual_stats["q3"],
            "mann_whitney_u": u_statistic,
            "p_value": p_value,
            "rank_biserial_r": rank_biserial,
            "direction": (
                "Higher in misinformation"
                if rank_biserial > 0
                else "Higher in factual information"
                if rank_biserial < 0
                else "No directional difference"
            ),
        })

    full = pd.DataFrame(full_rows)
    valid_p = full["p_value"].notna()
    full["fdr_adjusted_p"] = np.nan
    full["fdr_reject"] = False

    if valid_p.any():
        reject, adjusted, _, _ = multipletests(
            full.loc[valid_p, "p_value"].to_numpy(),
            alpha=alpha,
            method="fdr_bh",
        )
        full.loc[valid_p, "fdr_adjusted_p"] = adjusted
        full.loc[valid_p, "fdr_reject"] = reject

    paper = pd.DataFrame({
        "Dimension": full["dimension"],
        "Linguistic feature": full["feature"].str.replace("_", " ").str.title(),
        "Misinformation, mean (SD)": full.apply(
            lambda row: f'{row["misinformation_mean"]:.3f} ({row["misinformation_sd"]:.3f})',
            axis=1,
        ),
        "Misinformation, median [IQR]": full.apply(
            lambda row: (
                f'{row["misinformation_median"]:.3f} '
                f'[{row["misinformation_q1"]:.3f}, {row["misinformation_q3"]:.3f}]'
            ),
            axis=1,
        ),
        "Factual information, mean (SD)": full.apply(
            lambda row: f'{row["factual_mean"]:.3f} ({row["factual_sd"]:.3f})',
            axis=1,
        ),
        "Factual information, median [IQR]": full.apply(
            lambda row: (
                f'{row["factual_median"]:.3f} '
                f'[{row["factual_q1"]:.3f}, {row["factual_q3"]:.3f}]'
            ),
            axis=1,
        ),
        "Mann-Whitney U": full["mann_whitney_u"],
        "FDR-adjusted p": full["fdr_adjusted_p"].map(formatted_p),
        "Rank-biserial r": full["rank_biserial_r"],
        "Direction": full["direction"],
        "Significance": full["fdr_adjusted_p"].map(significance_stars),
    })

    return full, paper


def make_quality_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature, meta in FEATURE_META.items():
        values = pd.to_numeric(df[feature], errors="coerce")
        valid = values.dropna()
        rows.append({
            "dimension": meta["dimension"],
            "feature": feature,
            "total_n": len(df),
            "valid_n": int(valid.size),
            "missing_n": int(values.isna().sum()),
            "missing_percent": float(values.isna().mean() * 100),
            "mean": float(valid.mean()) if valid.size else np.nan,
            "sd": float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
            "median": float(valid.median()) if valid.size else np.nan,
            "q1": float(valid.quantile(0.25)) if valid.size else np.nan,
            "q3": float(valid.quantile(0.75)) if valid.size else np.nan,
            "min": float(valid.min()) if valid.size else np.nan,
            "max": float(valid.max()) if valid.size else np.nan,
            "zero_percent": float(valid.eq(0).mean() * 100) if valid.size else np.nan,
        })
    return pd.DataFrame(rows)


def detect_numeric_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {column.lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def make_sample_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for value, label in ((1, "Misinformation"), (0, "Factual information")):
        group = df.loc[df["information_type"].eq(value)]
        rows.append({
            "Information type": label,
            "N": len(group),
            "Percent": len(group) / len(df) * 100 if len(df) else np.nan,
            "Mean word count": group["word_count"].mean(),
            "SD word count": group["word_count"].std(ddof=1),
            "Median word count": group["word_count"].median(),
            "Q1 word count": group["word_count"].quantile(0.25),
            "Q3 word count": group["word_count"].quantile(0.75),
        })
    rows.append({
        "Information type": "Total",
        "N": len(df),
        "Percent": 100.0,
        "Mean word count": df["word_count"].mean(),
        "SD word count": df["word_count"].std(ddof=1),
        "Median word count": df["word_count"].median(),
        "Q1 word count": df["word_count"].quantile(0.25),
        "Q3 word count": df["word_count"].quantile(0.75),
    })
    return pd.DataFrame(rows)


def make_outcome_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    outcome_candidates = {
        "Retweets": ["retweet_count", "retweets", "repost_count"],
        "Likes": ["like_count", "likes"],
        "Replies": ["reply_count", "replies"],
        "Quote tweets": ["quote_count", "quote_tweet_count", "quote tweets"],
    }
    rows = []
    for outcome_label, candidates in outcome_candidates.items():
        column = detect_numeric_column(df, candidates)
        if not column:
            continue
        values_all = pd.to_numeric(df[column], errors="coerce")
        for type_value, type_label in ((1, "Misinformation"), (0, "Factual information")):
            values = values_all[df["information_type"].eq(type_value)].dropna()
            rows.append({
                "Outcome": outcome_label,
                "Source column": column,
                "Information type": type_label,
                "N": len(values),
                "Mean": values.mean(),
                "SD": values.std(ddof=1),
                "Median": values.median(),
                "Q1": values.quantile(0.25),
                "Q3": values.quantile(0.75),
                "Minimum": values.min(),
                "Maximum": values.max(),
                "Zero percent": values.eq(0).mean() * 100,
                "Variance/mean": (
                    values.var(ddof=1) / values.mean()
                    if values.mean() > 0
                    else np.nan
                ),
            })
    return pd.DataFrame(rows)


def make_definition_table() -> pd.DataFrame:
    rows = []
    for variable, meta in FEATURE_META.items():
        rows.append({
            "Variable": variable,
            "Dimension": meta["dimension"],
            "Construct": meta["construct"],
            "Operational definition": meta["definition"],
            "Analytical role": meta["role"],
            "Primary source text": (
                "text_syntax for lexical, syntactic and readability features; "
                "text_sentiment for sentiment features"
            ),
        })
    return pd.DataFrame(rows)


def preserve_columns(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    selected = []
    for column in (
        config["id_columns_to_keep"]
        + config["metadata_columns_to_keep"]
        + [
            "information_type",
            "information_type_label",
            "text_raw",
            "text_lexical",
            "text_syntax",
            "text_sentiment",
        ]
    ):
        if column in df.columns and column not in selected:
            selected.append(column)
    return selected


def add_model_ready_controls(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    followers_column = detect_numeric_column(
        df,
        ["followers_count", "followers count", "followers"],
    )
    if followers_column:
        followers = pd.to_numeric(df[followers_column], errors="coerce")
        followers = followers.where(followers >= 0)
        df["log_followers"] = np.log1p(followers)

    df["log_word_count"] = np.log1p(pd.to_numeric(df["word_count"], errors="coerce"))
    return df


def write_workbook(
    path: Path,
    sample_summary: pd.DataFrame,
    definitions: pd.DataFrame,
    rq1_paper: pd.DataFrame,
    rq1_full: pd.DataFrame,
    quality: pd.DataFrame,
    outcomes: pd.DataFrame,
    row_level: pd.DataFrame,
    run_info: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sample_summary.to_excel(writer, sheet_name="Table_2_Sample", index=False)
        definitions.to_excel(writer, sheet_name="Table_3_Definitions", index=False)
        rq1_paper.to_excel(writer, sheet_name="Table_4_RQ1_Paper", index=False)
        rq1_full.to_excel(writer, sheet_name="RQ1_Full_Statistics", index=False)
        quality.to_excel(writer, sheet_name="Feature_Quality", index=False)
        if not outcomes.empty:
            outcomes.to_excel(writer, sheet_name="Outcome_Descriptives", index=False)
        row_level.to_excel(writer, sheet_name="Row_Level_Features", index=False)
        run_info.to_excel(writer, sheet_name="Run_Info", index=False)

    format_workbook(path)


def format_workbook(path: Path) -> None:
    workbook = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    sub_fill = PatternFill("solid", fgColor="D9EAF7")
    thin = Side(style="thin", color="D9E2F3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border

        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = border

        for column_cells in worksheet.columns:
            letter = get_column_letter(column_cells[0].column)
            max_length = 0
            for cell in column_cells[:300]:
                value = "" if cell.value is None else str(cell.value)
                max_length = max(max_length, len(value))
            worksheet.column_dimensions[letter].width = min(max(max_length + 2, 11), 42)

        if worksheet.max_row >= 2 and worksheet.max_column >= 1:
            table_name = re.sub(r"[^A-Za-z0-9_]", "_", worksheet.title)
            if not table_name[0].isalpha():
                table_name = "T_" + table_name
            table = Table(displayName=table_name[:240], ref=worksheet.dimensions)
            table.tableStyleInfo = TableStyleInfo(
                name="TableStyleMedium2",
                showFirstColumn=False,
                showLastColumn=False,
                showRowStripes=True,
                showColumnStripes=False,
            )
            try:
                worksheet.add_table(table)
            except ValueError:
                pass

    rq1_sheet = workbook["Table_4_RQ1_Paper"]
    for cell in rq1_sheet["H"][1:]:
        cell.number_format = "0.000"
    for cell in rq1_sheet["I"][1:]:
        cell.number_format = "0.000"

    workbook.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract linguistic features and generate RQ1 paper tables."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    setup_logging(args.output_dir)

    try:
        config = load_config(args.config)
        input_path = find_input_file(args.input_dir, config.get("input_filename"))
        df = read_input(input_path, config.get("excel_sheet_name", 0))
        initial_n = len(df)

        label_column = resolve_column(
            df,
            config.get("label_column"),
            config["label_candidates"],
            required=True,
            purpose="information-type label",
        )
        df["information_type"] = build_information_type(
            df[label_column],
            config["misinformation_values"],
            config["factual_values"],
        )
        df = df.loc[df["information_type"].isin([0, 1])].copy()
        after_label_n = len(df)

        keep_column = resolve_column(
            df,
            config.get("analysis_keep_column"),
            config["analysis_keep_candidates"],
            required=False,
            purpose="analysis-keep",
        )
        if keep_column:
            df = df.loc[truthy_mask(df[keep_column])].copy()

        language_keep_column = resolve_column(
            df,
            None,
            config["language_keep_candidates"],
            required=False,
            purpose="language-keep",
        )
        if language_keep_column:
            df = df.loc[truthy_mask(df[language_keep_column])].copy()

        text_raw_column = resolve_column(
            df,
            config.get("text_raw_column"),
            config["text_raw_candidates"],
            required=True,
            purpose="raw text",
        )
        lexical_column = resolve_column(
            df,
            config.get("text_lexical_column"),
            config["text_lexical_candidates"],
            required=False,
            purpose="lexical text",
        )
        syntax_column = resolve_column(
            df,
            config.get("text_syntax_column"),
            config["text_syntax_candidates"],
            required=False,
            purpose="syntax text",
        )
        sentiment_column = resolve_column(
            df,
            config.get("text_sentiment_column"),
            config["text_sentiment_candidates"],
            required=False,
            purpose="sentiment text",
        )

        df["text_raw"] = df[text_raw_column].fillna("").astype(str)

        generated_versions = False
        if not all((lexical_column, syntax_column, sentiment_column)):
            generated_versions = True
            versions = df["text_raw"].map(make_text_versions)
            df["text_lexical"] = versions.map(lambda value: value[0])
            df["text_syntax"] = versions.map(lambda value: value[1])
            df["text_sentiment"] = versions.map(lambda value: value[2])
        else:
            df["text_lexical"] = df[lexical_column].fillna("").astype(str)
            df["text_syntax"] = df[syntax_column].fillna("").astype(str)
            df["text_sentiment"] = df[sentiment_column].fillna("").astype(str)

        df = df.loc[df["text_syntax"].str.contains(r"[A-Za-z]", regex=True, na=False)].copy()
        final_input_n = len(df)

        model_name = config["spacy_model"]
        try:
            nlp = spacy.load(model_name, disable=["ner"])
        except OSError as error:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed. "
                f"Run: python -m spacy download {model_name}"
            ) from error

        textstat.set_lang("en_US")
        texts = df["text_syntax"].tolist()
        docs = nlp.pipe(
            texts,
            batch_size=int(config["batch_size"]),
            n_process=int(config["n_process"]),
        )

        feature_rows = []
        sentiment_texts = df["text_sentiment"].tolist()
        for doc, syntax_text, sentiment_text in tqdm(
            zip(docs, texts, sentiment_texts),
            total=len(df),
            desc="Extracting linguistic features",
        ):
            feature_rows.append(
                extract_features_from_doc(doc, syntax_text, sentiment_text)
            )

        feature_df = pd.DataFrame(feature_rows, index=df.index)
        df = pd.concat([df, feature_df], axis=1)
        df = standardize_features(df)
        df = add_model_ready_controls(df)
        df["information_type"] = df["information_type"].astype(int)
        df["information_type_label"] = np.where(
            df["information_type"].eq(1),
            "Misinformation",
            "Factual information",
        )

        rq1_full, rq1_paper = make_rq1_table(
            df,
            alpha=float(config["fdr_alpha"]),
        )
        quality = make_quality_table(df)
        sample_summary = make_sample_summary(df)
        outcomes = make_outcome_descriptives(df)
        definitions = make_definition_table()

        columns_to_keep = preserve_columns(df, config)
        generated_columns = [
            "word_count",
            "unique_word_count",
            "content_word_count",
            "sentence_count",
            "finite_clause_count",
            "alphabetic_character_count",
            *FEATURE_META.keys(),
            *[f"z_{feature}" for feature in FEATURE_META],
            "log_word_count",
        ]
        if "log_followers" in df.columns:
            generated_columns.append("log_followers")

        row_level_columns = []
        for column in columns_to_keep + generated_columns:
            if column in df.columns and column not in row_level_columns:
                row_level_columns.append(column)

        if not config.get("include_raw_text_in_output", True):
            row_level_columns = [
                column
                for column in row_level_columns
                if column not in {"text_raw", "text_lexical", "text_syntax", "text_sentiment"}
            ]

        row_level = df[row_level_columns].copy()

        run_info = pd.DataFrame([
            {"Item": "Run time", "Value": datetime.now().isoformat(timespec="seconds")},
            {"Item": "Input file", "Value": str(input_path)},
            {"Item": "Initial rows", "Value": initial_n},
            {"Item": "Rows after label filtering", "Value": after_label_n},
            {"Item": "Final rows analysed", "Value": final_input_n},
            {"Item": "Label column", "Value": label_column},
            {"Item": "Analysis-keep column", "Value": keep_column or "Not used"},
            {"Item": "Language-keep column", "Value": language_keep_column or "Not used"},
            {"Item": "Text versions generated from raw text", "Value": generated_versions},
            {"Item": "spaCy model", "Value": model_name},
            {"Item": "spaCy version", "Value": spacy.__version__},
            {"Item": "FDR method", "Value": "Benjamini-Hochberg"},
            {
                "Item": "Important methodological note",
                "Value": (
                    "Finite-clause and POS-based measurements must be manually validated "
                    "before final publication. This workbook does not replace measurement validation."
                ),
            },
        ])

        args.output_dir.mkdir(parents=True, exist_ok=True)
        excel_path = args.output_dir / "monkeypox_language_analysis_results.xlsx"
        row_level_path = args.output_dir / "monkeypox_row_level_features.csv"
        rq1_path = args.output_dir / "table_rq1_linguistic_differences.csv"
        quality_path = args.output_dir / "feature_quality_summary.csv"

        write_workbook(
            excel_path,
            sample_summary,
            definitions,
            rq1_paper,
            rq1_full,
            quality,
            outcomes,
            row_level,
            run_info,
        )
        row_level.to_csv(row_level_path, index=False, encoding="utf-8-sig")
        rq1_paper.to_csv(rq1_path, index=False, encoding="utf-8-sig")
        quality.to_csv(quality_path, index=False, encoding="utf-8-sig")

        logging.info("Analysis completed successfully.")
        logging.info("Main workbook: %s", excel_path)
        logging.info("Row-level features: %s", row_level_path)
        logging.info("RQ1 table: %s", rq1_path)

    except Exception as error:
        logging.exception("Analysis failed: %s", error)
        print("\nERROR:", error)
        print("See output/analysis_run.log for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
