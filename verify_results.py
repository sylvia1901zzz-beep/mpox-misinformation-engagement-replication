"""Compare fresh results with frozen, aggregate reference estimates; no input rows are printed."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--larger', action='store_true')
args = parser.parse_args()
r = Path(__file__).resolve().parent
rows = []

def compare(fresh,reference,keys,metrics,expected,filter_spec=None):
    x = pd.read_csv(r/'results'/fresh)
    y = pd.read_csv(r/'reference'/reference)
    if filter_spec:
        x = x[x.specification == filter_spec]
    elif reference.startswith('RQ2_robust'):
        x = x[x.specification.isin(['Length_adjusted','Platform_adjusted'])]
    if reference == 'standardized_counts.csv':
        y = y.rename(columns={'m0_standardized':'m0','m1_standardized':'m1',
                              'ame_mis_minus_good':'difference','ame_sim_ci_low':'lo','ame_sim_ci_high':'hi'})
    z = x.merge(y,on=keys,how='outer',suffixes=('_fresh','_reference'),validate='one_to_one',indicator=True)
    if len(z)!=expected or not z['_merge'].eq('both').all() or z[keys].isna().any().any():
        raise ValueError(f'{fresh} vs {reference}: unmatched keys or incorrect row count')
    for metric in metrics:
        a, b = z[metric+'_fresh'], z[metric+'_reference']
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f'{fresh}: missing or infinite {metric}')
        q = metric in ('q','fdr_adjusted_p') or metric.endswith('_p_fdr')
        p = metric in ('p','raw_p')
        flips = int(((a<.05)!=(b<.05)).sum()) if q or p else None
        delta = float(abs(a-b).max())
        tolerance = 1e-7 if reference in ['RQ1_rank.csv','S6.csv','S7.csv','S4.csv'] else .02
        rows.append(dict(fresh=fresh,reference=reference,rows=expected,metric=metric,
                         max_absolute_difference=delta, tolerance=tolerance,
                         FDR_decision_changes=flips if q else None, raw_p_changes=flips if p else None))
compare('rq1_final_fdr_bootstrap_ci.csv','RQ1_rank.csv',['feature'],['rank_biserial_r','rank_biserial_ci_low','rank_biserial_ci_high','raw_p','fdr_adjusted_p'],10)
compare('rq2/common.csv','RQ2_common.csv',['outcome','feature'],['feature_coef','feature_irr','feature_p_fdr'],30,'Core')
compare('rq2/interactions.csv','RQ2_interactions.csv',['outcome','feature'],['interaction_coef','interaction_irr','interaction_p_fdr','factual_p_fdr','misinformation_p_fdr'],30,'Core')
compare('rq2/common.csv','RQ2_robust_common.csv',['specification','outcome','feature'],['feature_coef','feature_irr','feature_p_fdr'],60)
compare('rq2/interactions.csv','RQ2_robust_interactions.csv',['specification','outcome','feature'],['interaction_coef','interaction_irr','interaction_p_fdr'],60)
compare('rq2/account_interactions.csv','S3.csv',['feature'],['interaction_coef','interaction_irr','interaction_p_fdr'],10)
compare('rq2/information_type.csv','rq2_model2_final.csv',['outcome'],['type_coef','type_irr','type_p_fdr'],3,'Fully adjusted')
for cluster,ref,n in [('text','RQ3_text.csv',60),('account','S4.csv',12)]:
 compare('rq3_'+cluster+'/conditional_indirect.csv',ref,['family','mediator','condition'],['estimate','mu0','mu1','lo','hi','p','q'],n)
for f,keys,n in [('S6',['feature','model'],40),('S7',['feature','stratum'],24)]:
 compare(f+'.csv',f+'.csv',keys,['beta','lo','hi','p']+(['q'] if f=='S6' else []),n)

compare('rq2/predicted_counts.csv','standardized_counts.csv',['outcome'],['m0','m1','difference','lo','hi'],3)
compare('rq2/reference_accounts.csv','reference_account_predictions.csv',['outcome','follower_quantile','information_type'],['predicted_count'],18)
a = pd.DataFrame(rows)
a.to_csv(r/'results'/'validation_comparison.csv', index=False)
print('Main comparisons:',len(a),'metrics;',int(a.FDR_decision_changes.sum()),'FDR changes.')
if (a.FDR_decision_changes.fillna(0)>0).any() or (a.raw_p_changes.fillna(0)>0).any() or (a.max_absolute_difference>a.tolerance).any():
    raise SystemExit('Review numerical or threshold differences in validation_comparison.csv')

if args.larger:
    import subprocess, sys
    subprocess.run([sys.executable,str(r/'code/check_sensitivity.py')],check=True)
