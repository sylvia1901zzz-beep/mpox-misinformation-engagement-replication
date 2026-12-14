"""Reproduce finite-verb clause proxy and compare spaCy models.

Data provenance: 3,033-row lexical-corrected analysis file from the restricted archive.
Does not modify the original dataset. This is a robustness check, not a gold
standard linguistic annotation and not a complete rerun of RQ2/RQ3.

Run after installing both en_core_web_sm and en_core_web_lg:
  python compare_spacy_models.py
or:
  python compare_spacy_models.py --larger en_core_web_md
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
from importlib import metadata

import numpy as np
import pandas as pd
import spacy
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
FEATURES = ["average_word_length", "lexical_density", "rttr",
            "mean_sentence_length", "clauses_per_sentence",
            "flesch_reading_ease", "new_dale_chall", "polarity",
            "absolute_polarity", "subjectivity"]
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
FINITE_TAGS = {"VBD", "VBP", "VBZ", "MD"}
MEASURED = ["average_word_length", "lexical_density", "rttr",
            "mean_sentence_length", "clauses_per_sentence"]
COMPARED = ["sentence_count", "finite_clause_count", "syntax_word_count",
            "lexical_word_count", *MEASURED]


def get_valid_sentences(doc):
    return [sentence for sentence in doc.sents
            if any(t.is_alpha for t in sentence)]


def clause_proxy(doc):
    """Exact finite-verb based rule in the supplied language_feature_analysis.py."""
    total = 0
    for sentence in get_valid_sentences(doc):
        candidates = [t for t in sentence
                      if t.pos_ in {"VERB", "AUX"}
                      and ("Fin" in t.morph.get("VerbForm") or t.tag_ in FINITE_TAGS)]
        if candidates:
            total += len(candidates)
            continue
        if any(t.dep_ == "ROOT" and t.pos_ == "VERB" and t.tag_ == "VB"
               for t in sentence):
            total += 1
    return total


def process_model(data, model_name, batch_size=48):
    print(f"Loading spaCy model: {model_name}", flush=True)
    try:
        syntax_nlp = spacy.load(model_name, disable=["ner"])
    except OSError as err:
        raise RuntimeError(f"Install {model_name} first: python -m spacy download {model_name}") from err
    if not syntax_nlp.has_pipe("parser"):
        raise RuntimeError("The model requires the 'parser' pipeline for sentence segmentation")
    version = syntax_nlp.meta.get("version", "unknown")
    syntax_results = []
    for doc in syntax_nlp.pipe(data["text_syntax"].fillna("").astype(str),
                               batch_size=batch_size, n_process=1):
        sentences = get_valid_sentences(doc)
        syntax_word_count = sum(t.is_alpha and not t.is_space for t in doc)
        count = clause_proxy(doc)
        sentence_count = len(sentences)
        syntax_results.append({
            "syntax_word_count": syntax_word_count,
            "sentence_count": sentence_count,
            "finite_clause_count": count,
            "clauses_per_sentence": count / sentence_count if sentence_count else np.nan,
            "mean_sentence_length": syntax_word_count / sentence_count if sentence_count else np.nan,
        })
    del syntax_nlp

    # The submitted analysis used a separate, lexical-cleaned text version
    # and a separate spaCy run with the parser disabled for lexical indices.
    lexical_nlp = spacy.load(model_name, disable=["ner", "parser"])
    lexical_results = []
    for doc in lexical_nlp.pipe(data["text_lexical"].fillna("").astype(str),
                                batch_size=batch_size, n_process=1):
        tokens = [t for t in doc if t.is_alpha and not t.is_space]
        n = len(tokens)
        unique_types = len({t.text.lower() for t in tokens})
        content_count = sum(t.pos_ in CONTENT_POS for t in tokens)
        lexical_results.append({
            "lexical_word_count": n,
            "average_word_length": (sum(len(t.text) for t in tokens) / n if n else np.nan),
            "lexical_density": content_count / n if n else np.nan,
            "rttr": unique_types / math.sqrt(n) if n else np.nan,
        })
    return pd.concat([pd.DataFrame(syntax_results),pd.DataFrame(lexical_results)],axis=1),version


def equal_pct(a,b):
    a = pd.to_numeric(a,errors="coerce"); b=pd.to_numeric(b,errors="coerce")
    return float(np.mean(np.isclose(a.to_numpy(dtype=float),b.to_numpy(dtype=float),
                                    atol=1e-8,rtol=1e-8,equal_nan=True))*100)


def compare_vectors(base,alternative,comparison_label):
    out=[]
    for col in COMPARED:
        old=pd.to_numeric(base[col], errors="coerce")
        new=pd.to_numeric(alternative[col], errors="coerce")
        valid=(old.notna()&new.notna())
        diff=(new[valid]-old[valid])
        with np.errstate(invalid="ignore"):
            rho = spearmanr(old[valid],new[valid]).statistic if valid.sum()>2 and old[valid].nunique()>1 and new[valid].nunique()>1 else np.nan
        out.append({"comparison":comparison_label,"feature":col,
                    "n_compared":int(valid.sum()),
                    "exact_match_pct":equal_pct(old,new),
                    "changed_rows":int((~np.isclose(old.to_numpy(dtype=float),new.to_numpy(dtype=float),
                                                     rtol=1e-8,atol=1e-8,equal_nan=True)).sum()),
                    "mean_old":old.mean(),"mean_new":new.mean(),
                    "mean_new_minus_old":diff.mean() if len(diff) else np.nan,
                    "mean_abs_difference":diff.abs().mean() if len(diff) else np.nan,
                    "spearman_rho":rho})
    return out


def rq1_table(df,model):
    out=[]; pvalues=[]
    for col in FEATURES:
        mis=pd.to_numeric(df.loc[df.information_type.eq(1),col],errors="coerce").dropna()
        good=pd.to_numeric(df.loc[df.information_type.eq(0),col],errors="coerce").dropna()
        u,p=mannwhitneyu(mis,good,alternative="two-sided",method="asymptotic")
        row={"model":model,"feature":col,"mis_n":len(mis),"good_n":len(good),
             "mis_mean":mis.mean(),"good_mean":good.mean(),
             "mean_diff_mis_minus_good":mis.mean()-good.mean(),
             "mis_median":mis.median(),"good_median":good.median(),
             "mann_whitney_u":u,"raw_p":p,
             "rank_biserial_mis_minus_good":2*u/(len(mis)*len(good))-1}
        out.append(row);pvalues.append(p)
    adjusted=multipletests(pvalues,alpha=.05,method="fdr_bh")[1]
    for row,q in zip(out,adjusted):
        row["fdr_p"]=float(q);row["fdr_significant_05"]=bool(q<.05)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,default=ROOT/"input"/"final_3033.csv")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"output")
    ap.add_argument("--baseline",default="en_core_web_sm")
    ap.add_argument("--larger",default="en_core_web_lg")
    args=ap.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.input,low_memory=False)
    required=["text_syntax","text_lexical","information_type",*FEATURES,
              "sentence_count","finite_clause_count","lexical_word_count"]
    missing=[col for col in required if col not in df.columns]
    if missing:raise ValueError(f"Missing columns: {missing}")
    if len(df)!=3033:
        print(f"WARNING: Expected 3,033 rows; found {len(df)}. Verify selection.",file=sys.stderr)
    if set(df.information_type.unique())!={0,1}:
        raise ValueError("Unexpected information_type coding")
    if args.baseline==args.larger:raise ValueError("Baseline and larger model must differ")
    models={};versions={}
    for label,model in [("baseline",args.baseline),("larger",args.larger)]:
        values,ver=process_model(df,model)
        models[label]=values
        versions[label]={"model":model,"model_version":ver}
        values.to_csv(args.output_dir/f"{label}_recomputed_features.csv",index=False,encoding="utf-8-sig")

    recorded=df.copy()
    recorded["syntax_word_count"]=df["word_count"]
    # recorded text statistics were derived on syntax; lexical values corrected later.
    comparisons=[]
    comparisons+=compare_vectors(recorded,models["baseline"],"recorded_final_vs_new_sm")
    comparisons+=compare_vectors(models["baseline"],models["larger"],"sm_vs_larger")
    pd.DataFrame(comparisons).to_csv(args.output_dir/"paired_model_comparisons.csv",index=False,encoding="utf-8-sig")

    # 10-feature family for FDR: retain unchanged textstat/TextBlob values,
    # replace exactly the features that can vary with the spaCy pipeline.
    rq_rows=[]
    for label in ["baseline","larger"]:
        revised=df.copy()
        for col in MEASURED:
            revised[col]=models[label][col].values
        # Keep the analysis-ready count columns synchronized with the selected parser.
        for col in ("sentence_count", "finite_clause_count", "lexical_word_count"):
            revised[col] = models[label][col].values
        # The corrected lexical-density numerator also changes with POS assignments.
        revised["lexical_content_word_count"] = np.rint(
            models[label]["lexical_density"].to_numpy() *
            models[label]["lexical_word_count"].to_numpy()
        ).astype(int)
        for col in MEASURED:
            revised[f"z_{col}"]=(revised[col]-revised[col].mean())/revised[col].std(ddof=1)
        revised.to_csv(args.output_dir/f"{label}_analysis_ready.csv",index=False,encoding="utf-8-sig")
        rq_rows.extend(rq1_table(revised,label))
    pd.DataFrame(rq_rows).to_csv(args.output_dir/"rq1_sm_vs_larger.csv",index=False,encoding="utf-8-sig")

    qc=pd.DataFrame({
        "row_index_in_final_file":np.arange(len(df)),
        "information_type":df["information_type"],
        "text_syntax":df["text_syntax"],
        "sentence_count_sm":models["baseline"]["sentence_count"],
        "sentence_count_larger":models["larger"]["sentence_count"],
        "clause_count_sm":models["baseline"]["finite_clause_count"],
        "clause_count_larger":models["larger"]["finite_clause_count"],
        "clause_per_sentence_sm":models["baseline"]["clauses_per_sentence"],
        "clause_per_sentence_larger":models["larger"]["clauses_per_sentence"],
    })
    qc["abs_clause_count_delta"]=(qc.clause_count_larger-qc.clause_count_sm).abs()
    qc["abs_clause_ratio_delta"]=(qc.clause_per_sentence_larger-qc.clause_per_sentence_sm).abs()
    # Only rows with meaningful disagreement; retain original text locally.
    qc=qc.loc[(qc.abs_clause_count_delta>=1) | (qc.abs_clause_ratio_delta>=.5)]
    qc.sort_values(["abs_clause_count_delta","abs_clause_ratio_delta"],ascending=False).to_csv(
        args.output_dir/"rows_with_disagreement_for_check.csv",index=False,encoding="utf-8-sig")
    env={"python":sys.version,"spacy":spacy.__version__,"models":versions,
         "input_rows":len(df),"misinformation":int(df.information_type.eq(1).sum()),
         "good_information":int(df.information_type.eq(0).sum()),
         "note":"This is a parser/POS sensitivity check, not human-validated clause annotation."}
    (args.output_dir/"run_environment.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    print("Complete. Output:",args.output_dir.resolve())
    print(pd.DataFrame(comparisons).query("comparison=='sm_vs_larger'")[[
        "feature","exact_match_pct","mean_abs_difference","spearman_rho"]].to_string(index=False))
    print("\nKey RQ1 comparisons:\n",pd.DataFrame(rq_rows).query(
        "feature in ['clauses_per_sentence','lexical_density','mean_sentence_length']")[[
        "model","feature","mean_diff_mis_minus_good","fdr_p"]].to_string(index=False))

if __name__=="__main__":
    main()
