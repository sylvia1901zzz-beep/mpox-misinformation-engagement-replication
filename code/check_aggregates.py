"""Checks available to any reader; no access to restricted records is needed."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'reference'
TABLES = REF / 'submission_tables'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

def require(condition, label):
    if not condition:
        raise ValueError(label)

def check_bh(frame, raw, adjusted, n):
    require(len(frame) == n, f'{raw}: wrong family size')
    np.testing.assert_allclose(false_discovery_control(frame[raw].to_numpy()),
                               frame[adjusted], atol=1e-12, rtol=1e-9)

def numbers(cell):
    return [float(i) for i in re.findall(r'-?(?:\d*\.\d+|\d+)', cell.replace('−','-'))]

rank = pd.read_csv(REF/'RQ1_rank.csv')
check_bh(rank, 'raw_p', 'q', 10)
np.testing.assert_allclose(rank.q, rank.fdr_adjusted_p, atol=1e-12)
require(rank.feature.is_unique and (rank.misinformation_n==1069).all()
        and (rank.factual_n==1964).all(), 'Unexpected RQ1 sample or features')
np.testing.assert_allclose(rank.rank_biserial_r, 2*rank.mann_whitney_u/(1069*1964)-1)
for file, key in [('RQ2_common','feature'),('RQ2_interactions','interaction'),
                  ('RQ2_robust_common','feature'),('RQ2_robust_interactions','interaction')]:
    data = pd.read_csv(REF/(file+'.csv'))
    require(len(data) == (60 if 'robust' in file else 30), file)
    cols = ['outcome'] + (['specification'] if 'specification' in data else [])
    for _, block in data.groupby(cols):
        require(set(block.feature)==set(rank.feature),file)
        for term in [key] + (['factual','misinformation'] if file=='RQ2_interactions' else []):
            check_bh(block, term+'_p',term+'_p_fdr',10)
            np.testing.assert_allclose(np.exp(block[term+'_coef']),block[term+'_irr'], rtol=1e-9)
check_bh(pd.read_csv(REF/'S3.csv'),'interaction_p','interaction_p_fdr',10)
adj = pd.read_csv(REF/'rq2_model2_final.csv').set_index('outcome')
check_bh(adj, 'type_p','type_p_fdr',3)
t4 = pd.read_csv(TABLES/'Table4.csv')
for _, row in t4.iterrows():
    key = {'Retweets':'retweet_count','Likes':'like_count','Replies':'reply_count'}[row.iloc[0]]
    np.testing.assert_allclose(numbers(row.iloc[5]),adj.loc[key,['type_irr','type_ci_low','type_ci_high']].astype(float),atol=.000501)
for file, sizes in [('RQ3_text',[8,12,20,20]),('S4',[12])]:
    data = pd.read_csv(REF/(file+'.csv'))
    require(sorted(data.groupby('family').size())==sizes, file)
    require(not data.duplicated(['family','mediator','condition']).any(),file)
    for _, block in data.groupby('family'):
        check_bh(block,'p','q',len(block))
    np.testing.assert_allclose(data.mu1-data.mu0,data.estimate,atol=1e-10)
    if file=='RQ3_text':
        primary = data[data.family.str.startswith('Retweet primary')].set_index(['mediator','condition'])

s2 = pd.read_csv(TABLES/'S2.csv')
plot = pd.read_csv(ROOT/'figures/figure_2_data.csv')
require(len(s2)==len(plot)==12 and not plot.duplicated(list(plot.columns[:2])).any(), 'Figure 2 dimensions')
for (_, row), point in zip(s2.iterrows(),plot.itertuples(index=False,name=None),strict=True):
    name, condition = row.iloc[:2]
    t = {'Factual information':0, 'Misinformation':1}[condition]
    require((name,t)==point[:2], 'Figure 2 labels')
    np.testing.assert_allclose(numbers(row.iloc[4])+[row.iloc[6]],point[2:],atol=1e-12)
    ref = primary.loc[(name.lower().replace(' ','_'),['factual','misinformation'][t])]
    np.testing.assert_allclose(ref[['estimate','lo','hi','q']].astype(float),point[2:],atol=.000501)
matrix = pd.read_csv(TABLES/'S14_matrix.csv',index_col=0).to_numpy(int)
m = matrix[:6,:6]
require(matrix.shape==(7,7) and (m>=0).all(), 'S14 dimensions')
np.testing.assert_array_equal(m.sum(0), matrix[6,:6])
np.testing.assert_array_equal(m.sum(1), matrix[:6,6])
n = int(m.sum())
observed = np.trace(m)/n
expected = m.sum(0) @ m.sum(1)/n**2
kappa = (observed-expected)/(1-expected)
require(n==matrix[6,6]==120 and np.trace(m)==91 and round(kappa,3)==.657,'S14 agreement')
summary = dict(scope='aggregate checks only; no individual data or model refit',
               adjusted_irr=adj.type_irr.to_dict(), figure_2_points=len(plot),
               agreement_n=int(np.trace(m)), n=n, kappa=kappa)
(OUT/'aggregate_checks.json').write_text(json.dumps(summary,indent=2)+'\n', encoding='utf-8')
print(json.dumps(summary,indent=2))
