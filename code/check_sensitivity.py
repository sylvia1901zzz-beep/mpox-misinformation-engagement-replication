"""Check freshly fitted pipeline sensitivity results against rounded Table S13."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
TABLES = ROOT / 'reference' / 'submission_tables'
OUTCOMES = {'Retweets':'retweet_count','Likes':'like_count','Replies':'reply_count'}
checks = []

def table(key):
    return pd.read_csv(TABLES / f'S13_{key}.csv', dtype=str)

def check(label, model, cells, values, tol=.02):
    target = [float(x) for x in re.findall(r'-?(?:\d*\.\d+|\d+)',cells[0].replace('−','-'))]
    got = np.array(values[:-1],dtype=float)
    q = float(values[-1])
    if len(target)!=len(got) or not np.isfinite(values).all() or not 0<=q<=1:
        raise ValueError(label)
    text = cells[1].replace(' ','')
    bound = float(text.lstrip('<'))
    error = max(q-bound,0) if text.startswith('<') else abs(q-bound)
    checks.append(dict(analysis=label,model=model,max_estimate_or_ci_delta=max(abs(got-target)),
                       tolerance=tol,q_delta=error,FDR_decision_changed=(q<.05)!=(bound<.05)))

def bh(data, group, raw, q, size):
    for _, b in data.groupby(group):
        if len(b)!=size:
            raise ValueError('Incomplete family: '+raw)
        np.testing.assert_allclose(b[q],false_discovery_control(b[raw].to_numpy()),atol=1e-11)

def select(data, **keys):
    for key, value in keys.items():
        data = data[data[key]==value]
    if len(data)!=1:
        raise ValueError(f'Nonunique or missing estimate for {keys}')
    return data.iloc[0]

measure = pd.read_csv(OUT/'larger_measurement.csv')
if dict(zip(measure.feature,measure.changed))!={'lexical_density':470,'average_word_length':0,'rttr':0}:
    raise ValueError('Unexpected measurement changes')
rank = pd.read_csv(OUT/'larger_rq1_rank.csv')
adjusted = pd.read_csv(OUT/'larger_rq1_adjusted.csv')
bh(rank,['model'],'p','q',10)
bh(adjusted,['model','specification'],'p','q',10)
for i, model in enumerate(['sm','lg']):
    start = 1+2*i
    suffix = '_larger_density' if i else ''
    d = select(rank,model=model,feature='lexical_density')
    row = table('rq1').iloc[i]
    check('Rank comparison',model,row.iloc[3:5].tolist(),[d.r,d.lo,d.hi,d.q],.005)
    for _,row in table('adjusted').iterrows():
        d = select(adjusted,model=model,feature='lexical_density',specification=row.iloc[0])
        check('Adjusted: '+row.iloc[0],model,row.iloc[start:start+2].tolist(),[d.beta,d.lo,d.hi,d.q],.00051)
    for kind, term in [('common','feature'), ('interactions','interaction'), ('account_interactions','interaction')]:
        frame = pd.read_csv(OUT/('rq2'+suffix)/(kind+'.csv'))
        if len(frame)!=(10 if kind=='account_interactions' else 90):
            raise ValueError(kind)
        bh(frame,['outcome','specification'],term+'_p',term+'_p_fdr',10)
        if kind=='interactions':
            for cond in ['factual','misinformation']:
                bh(frame,['outcome','specification'],cond+'_p',cond+'_p_fdr',10)
            like = select(frame,outcome='like_count',specification='Core',feature='lexical_density')
            check('Factual like slope',model,table('summary').iloc[0,start:start+2].tolist(),
                  [like.factual_irr,like.factual_ci_low,like.factual_ci_high,like.factual_p_fdr])
        account = kind=='account_interactions'
        for _,row in table('account_interaction' if account else kind).iterrows():
            outcome,spec = ('retweet_count','Core') if account else (OUTCOMES[row.iloc[0]],row.iloc[1].replace(' ','_'))
            d = select(frame,feature='lexical_density',outcome=outcome,specification=spec)
            j = start if account else start+1
            check(f'{kind}: {outcome} {spec}',model,row.iloc[j:j+2].tolist(),
                  [d[term+'_'+k] for k in ('irr','ci_low','ci_high','p_fdr')])
    for cluster in ['text','account']:
        frame = pd.read_csv(OUT/('rq3_'+cluster+suffix)/'conditional_indirect.csv')
        if sorted(frame.groupby('family').size())!=([12] if cluster=='account' else [8,12,20,20]):
            raise ValueError('Unexpected bootstrap family sizes')
        for family, group in frame.groupby('family'):
            np.testing.assert_allclose(group.q,false_discovery_control(group.p.to_numpy()),atol=1e-10)
        supported = frame[frame.family.str.startswith('Retweet primary') & (frame.q<.05)]
        if set(zip(supported.mediator,supported.condition))!={(f,'misinformation') for f in ['average_word_length','flesch_reading_ease']}:
            raise ValueError('Primary retweet conclusions changed')
        for _,row in table('indirect').iterrows():
            if ('proxy' in row.iloc[0]) != (cluster=='account'):
                continue
            tag = 'Retweet primary' if row.iloc[0].startswith('Retweet') else OUTCOMES[row.iloc[0]]
            d = select(frame[frame.family.str.startswith(tag)], mediator='lexical_density',condition=row.iloc[1].lower())
            check('Indirect: '+row.iloc[0]+' '+row.iloc[1],model,row.iloc[start+1:start+3].tolist(),[d.estimate,d.lo,d.hi,d.q],.005)
report = pd.DataFrame(checks)
report.to_csv(OUT/'sensitivity_comparison.csv',index=False)
print('S13:',len(report),'comparisons;',report.FDR_decision_changed.sum(),'FDR changes relative to the corresponding pipeline.')
if len(report)!=66 or (report.max_estimate_or_ci_delta>report.tolerance).any() or (report.q_delta>.02).any() or report.FDR_decision_changed.any():
    raise SystemExit('Review sensitivity_comparison.csv')
