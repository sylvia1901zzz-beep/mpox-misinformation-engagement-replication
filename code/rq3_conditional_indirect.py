"""Refit all 30 normalized-text models, or the six primary account-proxy models.
Predefined testing families: 12, 8, 20, 20; no causal interpretation."""
import os, argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--cluster',choices=['text','account'],default='text');p.add_argument('--outcome',choices=['retweet_count','like_count','reply_count','all'],default='all');a=p.parse_args()
if a.cluster=='account' and a.outcome not in ('all','retweet_count'):
    p.error('Account-proxy analyses cover retweets only.')
root=Path(__file__).resolve().parents[1]
os.environ['MPOX_CLUSTER']='exact_text_cluster_id' if a.cluster=='text' else 'account_proxy_id'
os.environ['MPOX_RQ3_OUTPUT']=str(root/'results'/('rq3_'+a.cluster+('_larger_density' if os.environ.get('MPOX_VARIANT')=='larger_density' else '')))
import numpy as np,pandas as pd
import bootstrap_nb2 as nb
if a.cluster=='text':
    for f in ['rttr','mean_sentence_length','new_dale_chall','absolute_polarity']:
        nb.MEDS.append((f,'z_'+f,'Supplementary'));nb.M.append(nb.df['z_'+f].to_numpy(float))
outcomes=['retweet_count','like_count','reply_count'] if a.outcome=='all' else [a.outcome]
if a.cluster=='account': outcomes=['retweet_count']
rows=[]
for outcome in outcomes:
    nb.CURRENT_OUTCOME=outcome;nb.Y=nb.df[outcome].to_numpy(float)
    for j,(name,_,role) in enumerate(nb.MEDS):
        nb.run_one(j)
        r=pd.read_csv(nb.OUT/f'summary_{outcome}_{name}.csv').iloc[0]
        fam=('Retweet primary mediators (12 conditional indirect associations)' if role=='Primary' else 'Retweet supplementary mediators (8 conditional indirect associations)') if outcome=='retweet_count' else f'{outcome} exploratory family (20 conditional indirect associations)'
        if a.cluster=='account': fam='Retweet primary (12, account proxy)'
        for k,t in enumerate(['factual','misinformation']):
            prefix=f'nie_{t}_'
            rows.append(dict(family=fam,mediator=name,condition=t,estimate=r[prefix+'diff_estimate'],lo=r[prefix+'diff_ci_low'],hi=r[prefix+'diff_ci_high'],p=r[prefix+'empirical_p'],mu0=r[f'mu{k}0_estimate'],mu1=r[f'mu{k}1_estimate']))
        print(a.cluster,outcome,name,flush=True)
df=pd.DataFrame(rows);df['q']=df.groupby('family').p.transform(nb.bh);df.to_csv(nb.OUT/('conditional_indirect.csv' if a.outcome=='all' else 'conditional_indirect_'+a.outcome+'.csv'),index=False)
