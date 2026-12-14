"""Refit NB2 count regressions on the archived final analysis data.
Numerical optimizer and joint score covariance are inherited from bootstrap_nb2.py."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
import bootstrap_nb2 as nb
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'/('rq2_larger_density' if __import__('os').environ.get('MPOX_VARIANT')=='larger_density' else 'rq2'); OUT.mkdir(parents=True,exist_ok=True)
d=nb.df.merge(pd.read_csv(ROOT/'inputs'/'extra_counts.csv'),on='number',validate='one_to_one')
features=['average_word_length','lexical_density','rttr','mean_sentence_length','clauses_per_sentence','flesch_reading_ease','new_dale_chall','polarity','absolute_polarity','subjectivity']
outcomes=['retweet_count','like_count','reply_count']; T=d.information_type.to_numpy(); n=len(d)
# age scaling for the original RQ2 model (sample SD); scaling does not change estimands
age=(d.age-d.age.mean())/d.age.std(ddof=1)
dates=pd.get_dummies(d.date,drop_first=True,dtype=float)
account=np.column_stack([d.log_followers,age,d.ver]); ctrl=np.column_stack([account,dates]); base=np.column_stack([np.ones(n),T])
def fit(y,X,clusters):
    res=nb.fit_nb2(y,X); th=res.x; bread=np.linalg.inv(nb.num_hessian(th,y,X)); scores=nb.obs_scores(th,y,X)
    lev,inv=np.unique(clusters,return_inverse=True); sums=np.zeros((len(lev),len(th)));np.add.at(sums,inv,scores)
    cov=(bread@sums.T)@(bread@sums.T).T * len(lev)/(len(lev)-1)*(len(y)-1)/(len(y)-len(th))
    return th,cov,2*(len(th)+res.fun)
def effect(th,V,indices,prefix):
    c=np.zeros(len(th));c[indices]=1; b=c@th;se=np.sqrt(c@V@c);z=norm.ppf(.975)
    return dict(zip([prefix+x for x in ['coef','se','p','irr','ci_low','ci_high']],[b,se,2*norm.sf(abs(b/se)),np.exp(b),np.exp(b-z*se),np.exp(b+z*se)]))
def fdr(df,keys,prefix):
    df[prefix+'p_fdr']=df.groupby(keys)[prefix+'p'].transform(nb.bh)
def write(rows,name,keys,prefixes):
    x=pd.DataFrame(rows)
    for p in prefixes:fdr(x,keys,p)
    x.to_csv(OUT/(name+'.csv'),index=False)
info=[];common=[];inter=[];acc=[];means=[];typ=[]
for i,o in enumerate(outcomes):
    y=d[o].to_numpy(float)
    full=np.column_stack([base,ctrl])
    cutoff=d['followers count'].quantile(.99)
    for spec,X,mask,cl in [('Unadjusted',base,np.ones(n,bool),'exact_text_cluster_id'),('Account adjusted',np.column_stack([base,account]),np.ones(n,bool),'exact_text_cluster_id'),('Fully adjusted',full,np.ones(n,bool),'exact_text_cluster_id'),('Account proxy',full,np.ones(n,bool),'account_proxy_id'),('Exclude top 1% followers',full,d['followers count']<=cutoff,'exact_text_cluster_id')]:
        th,V,aic=fit(y[mask],X[mask],d.loc[mask,cl]);info.append(dict(outcome=o,specification=spec,n=int(mask.sum()),alpha_nb2=np.exp(th[-1]),aic=aic,**effect(th,V,[1],'type_')))
        if spec=='Fully adjusted':
            x0=X.copy();x0[:,1]=0;x1=X.copy();x1[:,1]=1;m0=np.exp(x0@th[:-1]).mean();m1=np.exp(x1@th[:-1]).mean()
            rng=np.random.default_rng(20261123+i)
            # Simulate in the historical formula order (intercept, date dummies, type, account controls).
            idx=[0,*range(5,X.shape[1]),1,2,3,4]
            x0=x0[:,idx]; x1=x1[:,idx]
            eig,U=np.linalg.eigh(V[np.ix_(idx,idx)]);root=(U*np.sqrt(np.maximum(eig,0)))@U.T
            diff=[]; sim0=[]; sim1=[]
            for _ in range(50):
                bs=th[idx]+rng.standard_normal((200,len(th)-1))@root.T
                a=np.exp(np.clip(bs@x0.T,-30,30)).mean(1);b=np.exp(np.clip(bs@x1.T,-30,30)).mean(1)
                sim0.extend(a);sim1.extend(b);diff.extend(b-a)
            means.append(dict(outcome=o,m0=m0,m1=m1,difference=m1-m0,lo=np.quantile(diff,.025),hi=np.quantile(diff,.975),m0_lo=np.quantile(sim0,.025),m0_hi=np.quantile(sim0,.975),m1_lo=np.quantile(sim1,.025),m1_hi=np.quantile(sim1,.975),raw_mis_mean=y[T==1].mean(),raw_good_mean=y[T==0].mean(),raw_mis_zero_pct=100*(y[T==1]==0).mean(),raw_good_zero_pct=100*(y[T==0]==0).mean()))
            for q,f in d['followers count'].quantile([.25,.5,.75]).items():
                for t in [0,1]:
                    xx=np.r_[1,t,np.log1p(f),age.median(),0,[int(col=='2022-07-09') for col in dates.columns]]
                    typ.append(dict(outcome=o,follower_quantile=q,followers=f,information_type=t,predicted_count=np.exp(xx@th[:-1])))
    for spec,extra in [('Core',np.empty((n,0))),('Length_adjusted',d[['log_word_count']]),('Platform_adjusted',d[['log_word_count','has_url','hashtag_count','mention_count']])]:
        for f in features:
            z=d['z_'+f].to_numpy()
            for kind,X,cl in [('common',np.column_stack([base,z,ctrl,extra]),'exact_text_cluster_id'),('interaction',np.column_stack([base,z,T*z,ctrl,extra]),'exact_text_cluster_id')]+([('account',np.column_stack([base,z,T*z,ctrl,extra]),'account_proxy_id')] if o=='retweet_count' and spec=='Core' else []):
                th,V,aic=fit(y,X,d[cl]); row=dict(outcome=o,specification=spec,feature=f,n=n,aic=aic,alpha_nb2=np.exp(th[-1]))
                if kind=='common': common.append(dict(**row,**effect(th,V,[2],'feature_')))
                else:
                    row.update(effect(th,V,[2],'factual_'));row.update(effect(th,V,[2,3],'misinformation_'));row.update(effect(th,V,[3],'interaction_'));(acc if kind=='account' else inter).append(row)
        print(o,spec,flush=True)
write(info,'information_type',['specification'],['type_']);write(common,'common',['specification','outcome'],['feature_']);write(inter,'interactions',['specification','outcome'],['interaction_','factual_','misinformation_']);write(acc,'account_interactions',['outcome'],['interaction_'])
pd.DataFrame(means).to_csv(OUT/'predicted_counts.csv',index=False);pd.DataFrame(typ).to_csv(OUT/'reference_accounts.csv',index=False)
raw=[]
for o in outcomes+['quote_count']:
    for t in [0,1]:
        y=d.loc[T==t,o];raw.append(dict(outcome=o,information_type=t,n=len(y),mean=y.mean(),sd=y.std(),median=y.median(),q1=y.quantile(.25),q3=y.quantile(.75),maximum=y.max(),zero_pct=(y==0).mean()*100))
pd.DataFrame(raw).to_csv(OUT/'observed_counts.csv',index=False)
