# Recalculating linguistic measurements

The final statistical input is the frozen 3,033-row archive. This document distinguishes reproducing measurements from re-running downstream statistical models.

## Main linguistic extraction

Section 3.2 of manuscript v1.1 documents the preprocessing rules: remove URLs and user handles, retain/segment hashtag content where possible, preserve nonstandard spellings, lowercase lexical tokens; preserve syntax punctuation, sentence boundaries and case; convert emoji placeholders to English descriptors for sentiment. The original standalone preprocessing script was not recovered. The archived 3,034-row preprocessing ledger contains the actual text variants and selection flags. `code/check_preprocessing.py` checks the ledger against membership, normalized-text clusters, account proxy partitions and exploratory source flags. `code/check_raw_sample.py` checks the source-label counts and exclusion against the provider's July file.

Use the documented main extraction environment: Python 3.11.9, spaCy 3.8.14, en_core_web_sm 3.8.0, TextBlob 0.20.0 (default PatternAnalyzer), textstat 0.7.13 (US English). Install the model separately using the official spaCy model release for 3.8.0. The remaining dependencies are in requirements-nlp.txt; exact historical versions for those additional libraries are not asserted.

For authorized local inputs:

```sh
python feature_extraction/language_feature_analysis.py --config feature_extraction/config.json --input-dir inputs/preprocessing --output-dir results/nlp_initial
python feature_extraction/recompute_lexical_features.py --input results/nlp_initial/monkeypox_row_level_features.csv --output-dir results/nlp_lexical --spacy-model en_core_web_sm
```

The first archived script extracts measurements from saved text variants; the second ensures lexical measures are based on `text_lexical` and uses alphabetic tokens. The interim spaCy syntax fields are NOT the final syntax indicators. Use L2SCA outputs below. Keep the frozen final data intact and compare new feature outputs by row key; do not automatically replace the publication input.

## Syntactic complexity (L2SCA)

L2 Syntactic Complexity Analyzer 4.2.2 (Lu, 2010, doi:10.1075/ijcl.15.4.02lu). The historical archive name is L2SCA-2023-08-15.tgz (internal README reports 4.2.1); archived SHA256 is 1cf48c2963b31182a4450e6e3298fbd2720a9c1cd08886029b41fe457d65b4f1. Use the same official release with the bundled Stanford parser dated 2020-11-17 and Tregex engine. Use JDK 11 or later with the Java compiler. The batch counter reads the thirteen patterns from the locally supplied analyzeFolder.py without executing it; historical comparison of 60 inputs × 24 output fields was an exact match with the official analyzer. Do not redistribute the third-party tools or jars here.

```sh
python feature_extraction/l2sca/extract_syntax.py --input inputs/archived_lexical_corrected.csv --output results/l2sca --vendor vendor/L2SCA-2023-08-15 --archive vendor/L2SCA-2023-08-15.tgz --pilot-reference inputs/l2sca_pilot_reference.csv
python feature_extraction/l2sca/summarize_syntax.py --input inputs/archived_lexical_corrected.csv --output results/l2sca
```

A fresh output directory is recommended. The parser processes the original `text_syntax` plus a trailing newline. The batch script checks the archive checksum and the 60 archived official reference rows; extraction generates a row manifest. Final MLS = W/S and C/S = C/S using the archived four-decimal analyzer outputs. The separate C/S length-only check uses exact count ratios. For downstream analysis compare the new syntax columns and standardized values to inputs/analysis.csv; the original final model input additionally includes account and posting variables.

## Larger-model sensitivity

The historical comparison used Python 3.11.0, spaCy 3.8.11 and en_core_web_sm and en_core_web_lg both 3.8.0. Use a separate environment with `requirements-sensitivity.txt` and install both model packages separately. The archived measurement script is `feature_extraction/compare_spacy_models.py`. Run it with the pre-L2SCA lexical-corrected data:

```sh
python feature_extraction/compare_spacy_models.py --input inputs/archived_lexical_corrected.csv --output-dir results/spacy_sensitivity --baseline en_core_web_sm --larger en_core_web_lg
```

The final paper's relevant sensitivity analysis changes lexical density only; L2SCA syntax remains fixed. The statistical driver uses the archived larger density and corresponding z-scores from larger_lexical.csv (not the obsolete spaCy syntactic metrics). It re-estimates all members of the relevant FDR families. The other two lexical indicators are unchanged.

## Verification boundary

The statistical driver uses archived feature values; it does not call the extraction scripts. The syntax summaries can also be reproduced from archived counts: copy the authorized `inputs/l2sca_count_reference.csv` to `results/l2sca/l2sca_3033_official_equivalent_raw.csv` and run only the second L2SCA command. This checks the postprocessing, not the parser. Keep intermediate text, annotations and parser output outside Git. See [validation](../validation/README.md).
