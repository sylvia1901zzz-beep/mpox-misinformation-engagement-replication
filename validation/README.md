# Replication checks

The statistical workflow was tested in Python 3.12.16 using the versions in the main requirements file. The driver recalculates statistics from authorized analytical inputs, not from the aggregate tables. The archive audit and plotting paths intentionally use saved results.

## What was checked

- The July file contained 5,787 rows. The two retained labels accounted for 3,034 rows; excluding one explicit retweet yielded 1,069 misinformation and 1,964 comparison posts. The preprocessing ledger, labels, source flags, 2,397 normalized text clusters and 2,266 account proxy clusters were checked against the archive.
- RQ1: all ten rank comparisons and their 3,000-resample intervals matched the reference. Reprocessing the archived L2SCA counts reproduced both syntax measures and their standardized values for every row.
- RQ2: the primary run refitted 15 information-type, 90 common-slope, 90 interaction and 10 account-proxy interaction models. The adjusted IRRs for retweets, likes and replies were 1.620294, 3.069558 and 2.121331, respectively. The archived estimates round to 1.620, 3.070 and 2.122. The largest absolute discrepancy in these IRRs was 0.000816. The S8 simulation uses the historical coefficient order. Its endpoints may still differ slightly because the fitted coefficients and covariance matrices differ.
- RQ3: 60 conditional estimates with normalized text clusters and 12 with account proxy clusters were calculated with 5,000 one-step bootstrap draws. The largest absolute difference in the 60 point estimates was 0.000515.
- S13: larger-pipeline lexical density differed in 470 records. The model comparison reruns both sets of inputs, not the original spaCy tagging. We use paired within-group resamples in the same order as RQ1. The larger-pipeline rank interval is approximately [−0.384, −0.305] rather than the archived [−0.382, −0.307]. The historical alternative bootstrap stream has not been independently recovered. Both intervals exclude zero.
- S14: agreement was 91/120 (75.83%); unweighted Cohen's kappa was 0.65677. This is agreement between coders, not label accuracy.

## Reading the reports

[Main comparisons](validation_comparison.csv) lists 54 metric-level checks, not 54 models. The comparisons use full-precision reference files. [Sensitivity comparisons](sensitivity_comparison.csv) lists 66 comparisons against rounded S13 values. No checked FDR decision changed **relative to the corresponding reference**. Some exploratory associations differ **between** the small and large pipelines. For example, the factual-condition like indirect association crosses the adjusted .05 threshold. No equivalence of all coefficients is implied.

Absolute thresholds in the reports are implementation checks for unexpected drift, not inferential equivalence margins. The scripts separately check significance decisions using unrounded refit values. The main workflow uses SciPy NB2 estimation, not the historical statsmodels optimizer. The optional statsmodels scripts and complete fresh NLP extraction are not certified by these tests. No standalone raw preprocessing program is included. The reference sheets are preserved separately from generated results.
