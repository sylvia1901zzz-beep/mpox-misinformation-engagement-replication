import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0,str(Path(__file__).parent))
import importlib
code=importlib.import_module('fit_rq2_statsmodels')
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'inputs'/'analysis.csv'
OUTPUT=ROOT/'results'/'archived_estimator';OUTPUT.mkdir(parents=True,exist_ok=True)
D=code.prepare_data(DATA).merge(pd.read_csv(ROOT/'inputs'/'extra_counts.csv'),on='number',validate='one_to_one')
controls='log_followers + z_account_age + verified + C(post_date)'
levels=D['followers count'].quantile([.25,.5,.75]).to_dict()
if code.HAS_ALARM:
 import signal
 signal.signal(signal.SIGALRM, code.alarm_handler)
age_median=float(D['z_account_age'].median())
summary=[];typical=[]
for outcome in ['retweet_count','like_count','reply_count']:
 print('FITTING',outcome,flush=True)
 use=code.complete_case_data(D,[outcome,'information_type','log_followers','z_account_age','verified','post_date','exact_text_cluster_id']).copy()
 model,estimator,alpha=code.fit_nb2(f'{outcome} ~ information_type + {controls}', use, outcome,'exact_text_cluster_id', 120)
 print('model',estimator,'n',len(use),'beta',model.params['information_type'],'irr',np.exp(model.params['information_type']),'alpha',alpha,flush=True)
 d0=use.copy();d1=use.copy();d0['information_type']=0;d1['information_type']=1
 m0=np.array(model.predict(d0));m1=np.array(model.predict(d1));diff=m1-m0
 b=model.params;cov=model.cov_params()
 exog_names=list(model.model.exog_names)[:model.model.exog.shape[1]]
 X=model.model.exog;ind=exog_names.index('information_type'); x0=X.copy();x0[:,ind]=0; x1=X.copy();x1[:,ind]=1
 # beta only, exclude alpha if present
 cov_beta=cov.loc[exog_names,exog_names].to_numpy()
 n=len(use)
 def interval(val,grad):
  se=float(np.sqrt(max(grad@cov_beta@grad,0.)))
  return se, val-1.959963984540054*se,val+1.959963984540054*se
 grad0=(x0*m0[:,None]).mean(0);grad1=(x1*m1[:,None]).mean(0);grad=grad1-grad0
 ame=float(diff.mean()); ame_se,ame_lo,ame_hi=interval(ame,grad)
 s0,se0lo,se0hi=interval(m0.mean(),grad0);s1,se1lo,se1hi=interval(m1.mean(),grad1)
 out={'outcome':outcome,'n':len(use),'clusters':use.exact_text_cluster_id.nunique(),'estimate_method':estimator,'irr':float(np.exp(b['information_type'])),'irr_lo':float(np.exp(b['information_type']-1.95996398454*model.bse['information_type'])),'irr_hi':float(np.exp(b['information_type']+1.95996398454*model.bse['information_type'])),'m0_standardized':m0.mean(),'m0_lo':se0lo,'m0_hi':se0hi,'m1_standardized':m1.mean(),'m1_lo':se1lo,'m1_hi':se1hi,'ame_mis_minus_good':ame,'ame_se':ame_se,'ame_lo':ame_lo,'ame_hi':ame_hi,'ame_p':2*norm.sf(abs(ame/ame_se)),'raw_mis_mean':use.loc[use.information_type==1,outcome].mean(),'raw_good_mean':use.loc[use.information_type==0,outcome].mean(),'raw_mis_zero_pct':100*(use.loc[use.information_type==1,outcome]==0).mean(),'raw_good_zero_pct':100*(use.loc[use.information_type==0,outcome]==0).mean()}
 # Cluster-robust coefficient-covariance parametric simulation for asymmetric count-scale CIs.
 rng=np.random.default_rng(20261122+{'retweet_count':1,'like_count':2,'reply_count':3}[outcome])
 eigval,eigvec=np.linalg.eigh(cov_beta)
 eigval=np.maximum(eigval,0)
 root=(eigvec*np.sqrt(eigval))@eigvec.T
 meanbeta=np.array([float(b[k]) for k in exog_names])
 n_draw=10000
 means0=[];means1=[];ames=[]
 for st in range(0,n_draw,200):
  bs=meanbeta[None,:]+rng.standard_normal((min(200,n_draw-st),len(meanbeta)))@root.T
  pred0=np.exp(np.clip(bs@x0.T,-30,30)).mean(axis=1)
  pred1=np.exp(np.clip(bs@x1.T,-30,30)).mean(axis=1)
  means0.extend(pred0);means1.extend(pred1);ames.extend(pred1-pred0)
 for key,arr in [('m0_sim',means0),('m1_sim',means1),('ame_sim',ames)]:
  lo,hi=np.quantile(arr,[.025,.975])
  out[key+'_ci_low']=float(lo);out[key+'_ci_high']=float(hi)
 out['ame_sim_pr_negative']=float(np.mean(np.array(ames)<=0))
 summary.append(out)
 for q,f in levels.items():
  for t in [0,1]:
   row={'information_type':t,'log_followers':float(np.log1p(f)),'z_account_age':age_median,'verified':0,'post_date':'2022-07-09'}
   p=float(np.array(model.predict(pd.DataFrame([row])))[0]);typical.append({'outcome':outcome,'follower_quantile':q,'followers':float(f),'information_type':t,'predicted_count':p,'account_age_standardized':age_median,'verified':0,'post_date':'2022-07-09'})
 print('RESULT',out,flush=True)
 S=pd.DataFrame(summary);S.to_csv(OUTPUT/'standardized_counts.csv',index=False)
 pd.DataFrame(typical).to_csv(OUTPUT/'reference_account_predictions.csv',index=False)
print('\nCOMPLETED\n',S[['outcome','irr','m0_standardized','m1_standardized','ame_mis_minus_good','ame_lo','ame_hi']].to_string(index=False))
