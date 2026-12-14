"""S13: re-evaluate lexical density using larger-pipeline archived values.
All other features unchanged; FDR across ten indicators per specification."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import mannwhitneyu,norm,spearmanr,false_discovery_control
root=Path(__file__).resolve().parents[1];d=pd.read_csv(root/'inputs'/'analysis.csv');v=pd.read_csv(root/'inputs'/'larger_lexical.csv').set_index('number').loc[d.number]
features=['average_word_length','lexical_density','rttr','mean_sentence_length','clauses_per_sentence','flesch_reading_ease','new_dale_chall','polarity','absolute_polarity','subjectivity']
g=d.information_type.to_numpy();n=len(g);age=(pd.to_datetime(d.created_at)-pd.to_datetime(d['user created at'])).dt.total_seconds()/86400;age=(age-age.mean())/age.std(ddof=0)
dates=pd.get_dummies(d.created_at.str[:10],drop_first=True,dtype=float)
core=np.column_stack([np.ones(n),g,d.log_followers,age,d['user is verified'],d.has_url,d.hashtag_count,d.mention_count,dates])
rows=[];rank=[];measure=[]
for f in ['average_word_length','lexical_density','rttr']:
 a=d[f].to_numpy();b=v[f].to_numpy();measure.append(dict(feature=f,changed=int((abs(a-b)>1e-10).sum()),mean_sm=a.mean(),mean_lg=b.mean(),spearman=spearmanr(a,b).statistic))
for model in ['sm','lg']:
 x=d.copy()
 if model=='lg':x['lexical_density']=v.lexical_density.to_numpy()
 rng=np.random.default_rng(20260705);temp=[]
 for f in features:
  y=x[f].to_numpy();a=y[g==1];b=y[g==0];u,p=mannwhitneyu(a,b,method='asymptotic');boot=[]
  # Use paired draws for both pipelines; match the feature order in the primary RQ1 run.
  if f=='average_word_length':
   for _ in range(3000):
    rng.integers(0,len(a),len(a)); rng.integers(0,len(b),len(b))
  if f=='lexical_density':
   for _ in range(3000):
    aa=rng.choice(a,len(a));bb=rng.choice(b,len(b));boot.append(2*mannwhitneyu(aa,bb,method='asymptotic').statistic/(len(a)*len(b))-1)
  temp.append(dict(model=model,feature=f,mis_mean=a.mean(),fact_mean=b.mean(),r=2*u/(len(a)*len(b))-1,lo=np.quantile(boot,.025) if boot else np.nan,hi=np.quantile(boot,.975) if boot else np.nan,p=p))
 for rr,q in zip(temp,false_discovery_control([r['p'] for r in temp])):rr['q']=q
 rank.extend(temp)
 for label,X in [('Unadjusted',core[:,:2]),('Account/post adjustment',core),('Account/post + length',np.column_stack([core,np.log1p(d.word_count)])),('Account/post + proxy flags',np.column_stack([core,d.bioflag,d.clientflag]))]:
  pinv=np.linalg.pinv(X);lev=(pinv.T*X).sum(1);temp=[]
  for f in features:
   y=x[f].to_numpy();b=pinv@y;se=np.linalg.norm(pinv[1]*(y-X@b)/(1-lev));temp.append(dict(model=model,specification=label,feature=f,beta=b[1],lo=b[1]-norm.ppf(.975)*se,hi=b[1]+norm.ppf(.975)*se,p=2*norm.sf(abs(b[1]/se))))
  for rr,q in zip(temp,false_discovery_control([r['p'] for r in temp])):rr['q']=q
  rows.extend(temp)
out=root/'results';out.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(out/'larger_rq1_adjusted.csv',index=False);pd.DataFrame(rank).to_csv(out/'larger_rq1_rank.csv',index=False);pd.DataFrame(measure).to_csv(out/'larger_measurement.csv',index=False)
