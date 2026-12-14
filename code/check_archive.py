"""Run from any directory with Python, NumPy, pandas and SciPy."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, false_discovery_control, mannwhitneyu
import bootstrap_nb2 as nb

base=Path(__file__).resolve().parents[1]
inputs,output=base/'reference'/'archived_inputs',base/'results'
d=nb.df
features=pd.read_csv(next(inputs.glob('rq1_L2*'))).feature.tolist()
syntaxes=['clauses_per_sentence','mean_sentence_length']
g=d.information_type
date=d.date
allrows=np.ones(len(d),dtype=bool)
assert len(d)==3033 and g.sum()==1069 and nb.G==2266 and d.exact_text_cluster_id.nunique()==2397
assert np.allclose(d.clauses_per_sentence,d.L2SCA_C/d.L2SCA_S,atol=.000051)
assert np.allclose(d.mean_sentence_length,d.L2SCA_W/d.L2SCA_S,atol=.000051)
assert np.allclose(d.log_word_count,np.log1p(d.lexical_word_count))
def design(mask,adjust,length=False,proxies=False):
    sub=d.loc[mask]
    X=pd.DataFrame({'intercept':1.,'type':sub.information_type})
    if adjust:
        for c in ['log_followers','zage','ver','has_url','hashtag_count','mention_count']:
            if sub[c].nunique()>1: X[c]=sub[c]
        X=pd.concat([X,pd.get_dummies(sub.date,drop_first=True,dtype=float)],axis=1)
    if length:X['length']=np.log1p(sub.word_count)
    if proxies:X[['bioflag','clientflag']]=sub[['bioflag','clientflag']]
    return X.to_numpy(float)

def ols_rows(mask, X, names):
    rows=[]
    pinv=np.linalg.pinv(X)
    assert np.linalg.matrix_rank(X)==X.shape[1]
    lev=(X*pinv.T).sum(1)
    assert lev.max()<1-1e-7
    for f in names:
        y=d.loc[mask,f].to_numpy()
        b=pinv@y
        se=np.linalg.norm(pinv[1]*(y-X@b)/(1-lev))
        rows.append(dict(feature=f,n=len(y),mis_n=int(g[mask].sum()),good_n=int((1-g[mask]).sum()),beta=b[1],se=se,lo=b[1]-norm.ppf(.975)*se,hi=b[1]+norm.ppf(.975)*se,p=2*norm.sf(abs(b[1]/se))))
    return pd.DataFrame(rows)
def save(df,name):
    df.to_csv(output/(name+'.csv'),index=False)
def bh(s):
    assert s.notna().all()
    return false_discovery_control(s.to_numpy())
s6=[]
for name,adj,length,proxy in [('Unadjusted',False,False,False),('Account/post adjustment',True,False,False),('Account/post + length',True,True,False),('Account/post + proxy flags',True,False,True)]:
    v=ols_rows(allrows,design(allrows,adj,length,proxy),features);v['model']=name;v['q']=bh(v.p);s6.append(v)
save(pd.concat(s6),'S6')
s7=[]
for name,mask in [('Jul09 only',date=='2022-07-09'),('Nonverified only',d.ver==0),('URL present',d.has_url==1),('URL absent',d.has_url==0),('Unmarked account bios',d.bioflag==0),('One per account-proxy',d.keep_account)]:
    v=ols_rows(mask,design(mask,True,True,name=='One per account-proxy'),['average_word_length','flesch_reading_ease',*syntaxes])
    v['stratum']=name;s7.append(v)
save(pd.concat(s7),'S7')

# Use the archived MLE likelihood and a joint beta/log-dispersion sandwich.
def nb_cluster(y,X,groups,j):
    theta=nb.fit_nb2(y,X).x
    bread=np.linalg.inv(nb.num_hessian(theta,y,X));scores=nb.obs_scores(theta,y,X)
    levels,inverse=np.unique(groups,return_inverse=True)
    sums=np.zeros((len(levels),len(theta)));np.add.at(sums,inverse,scores)
    correction=len(levels)/(len(levels)-1)*(len(y)-1)/(len(y)-len(theta))
    covariance=(bread@sums.T)@(bread@sums.T).T*correction
    b=theta[j];se=np.sqrt(covariance[j,j])
    return b,se,2*norm.sf(abs(b/se)),np.exp(b),np.exp(b-norm.ppf(.975)*se),np.exp(b+norm.ppf(.975)*se),np.exp(theta[-1])
r1=pd.read_csv(next(inputs.glob('rq1_L2*')))
for i,r in r1.iterrows():
    u,p=mannwhitneyu(d.loc[g==1,r.feature],d.loc[g==0,r.feature],method='asymptotic')
    assert np.isclose(u,r.mann_whitney_u) and np.isclose(p,r.raw_p,rtol=1e-8,atol=1e-300)
r1['q']=bh(r1.raw_p);save(r1,'RQ1_rank')
fitchecks=[]
m3=pd.read_csv(next(inputs.glob('rq2_model3_all10*')))
m4=pd.read_csv(next(inputs.glob('rq2_model4_all10*')))
rob4=pd.read_csv(next(inputs.glob('rq2_robustness_updated*')))
rob3=pd.read_csv(inputs/'rq2_model3_robustness_final.csv')
for i,r in rob3[rob3.feature.isin(syntaxes)].iterrows():
    z=d['z_'+r.feature]
    X=np.column_stack([nb.Xm,z,d.log_word_count])
    if r.specification=='Platform_adjusted': X=np.column_stack([X,d.has_url,d.hashtag_count,d.mention_count])
    y=d[r.outcome].to_numpy(float)
    vals=nb_cluster(y,X,d.exact_text_cluster_id,nb.Xm.shape[1])
    for col,val in zip(['feature_coef','feature_se','feature_p','feature_irr','feature_ci_low','feature_ci_high','alpha_nb2'],vals):rob3.loc[i,col]=val
    rob3.loc[i,'aic']=2*(X.shape[1]+1)+2*nb.fit_nb2(y,X).fun
    rob3.loc[i,'estimator']='MLE_NB2'
def verify_q(df,groups,raw,adj,count,check=True):
    assert df.groupby(groups)[raw].count().eq(count).all()
    q=df.groupby(groups)[raw].transform(bh)
    if check:
        delta=(df[adj]-q).abs().max();fitchecks.append((adj,delta))
        assert delta<1e-10,(adj,delta)
    df[adj]=q
verify_q(m3,'outcome','feature_p','feature_p_fdr',10)
for p in ['interaction','factual','misinformation']:verify_q(m4,'outcome',p+'_p',p+'_p_fdr',10)
verify_q(rob4,['specification','outcome'],'interaction_p','interaction_p_fdr',10)
verify_q(rob3,['specification','outcome'],'feature_p','feature_p_fdr',10,False)
for n,df in [('RQ2_common',m3),('RQ2_interactions',m4),('RQ2_robust_common',rob3),('RQ2_robust_interactions',rob4)]:save(df,n)
acc=pd.read_csv(inputs/'rq2_retweet_account_proxy_robustness.csv')
for i,r in acc[acc.feature.isin(syntaxes)].iterrows():
    z=d['z_'+r.feature]
    X=np.column_stack([np.ones(len(d)),g,z,g*z,nb.C]);y=d.retweet_count.to_numpy(float)
    vals=nb_cluster(y,X,d.account_proxy_id,3)
    ref=m4[(m4.feature==r.feature)&(m4.outcome=='retweet_count')].iloc[0]
    textfit=nb_cluster(y,X,d.exact_text_cluster_id,3)
    assert abs(ref.interaction_coef-textfit[0])<.001 and abs(ref.interaction_se-textfit[1])<.001
    for col,val in zip(['interaction_coef','interaction_se','interaction_p','interaction_irr','interaction_ci_low','interaction_ci_high'],vals):acc.loc[i,col]=val
verify_q(acc,'outcome','interaction_p','interaction_p_fdr',10,False)
acc=acc[['feature','interaction_coef','interaction_se','interaction_p','interaction_irr','interaction_ci_low','interaction_ci_high','interaction_p_fdr']].merge(m4[m4.outcome=='retweet_count'][['feature','interaction_p_fdr']].rename(columns={'interaction_p_fdr':'text_q'}),validate='one_to_one');save(acc,'S3')

rq3=pd.read_csv(next(inputs.glob('rq3_all_outcomes_with*')))
def indirect(frame,groupcol,check=False):
    result=[]
    for key,block in frame.groupby(groupcol):
        vals=[]
        for _,r in block.iterrows():
            for k,t in enumerate(['factual','misinformation']):
                p='nie_'+t+'_'
                vals.append(dict(family=key,mediator=r.mediator,condition=t,estimate=r[p+'diff_estimate'],lo=r[p+'diff_ci_low'],hi=r[p+'diff_ci_high'],p=r[p+'empirical_p'],old_q=r[p+'fdr_p'],mu0=r[f'mu{k}0_estimate'],mu1=r[f'mu{k}1_estimate']))
        v=pd.DataFrame(vals);v['q']=bh(v.p)
        assert np.allclose(v.mu1-v.mu0,v.estimate)
        if check:assert np.allclose(v.q,v.old_q)
        result.append(v.drop(columns='old_q'))
    return pd.concat(result)
text3=indirect(rq3,'testing_family',True);save(text3,'RQ3_text')
nb.CURRENT_OUTCOME='retweet_count';nb.Y=d.retweet_count.to_numpy(float)
nb.run_one(next(i for i,t in enumerate(nb.MEDS) if t[0]=='clauses_per_sentence'))
new=pd.read_csv(output/'summary_retweet_count_clauses_per_sentence.csv')
account=pd.read_csv(inputs/'rq3_retweet_account_proxy_full.csv')
account=pd.concat([account[account.mediator!='clauses_per_sentence'],new])
account['family']='Retweet primary (12, account proxy)'
s4=indirect(account,'family');assert len(s4)==12
save(s4,'S4')
print(pd.concat(s6).query('feature in @syntaxes')[['feature','model','beta','lo','hi','p','q']].to_string(index=False));print(pd.concat(s7).query('feature in @syntaxes')[['feature','stratum','beta','lo','hi','p']].to_string(index=False));print('Largest archival q discrepancies',fitchecks)

# Reproduce the separately reported length-only standardization with the same spline space.
from scipy.interpolate import BSpline
x=np.log(d.word_count.to_numpy(float))
knots=np.r_[[x.min()]*4,np.median(x),[x.max()]*4]
spline=BSpline.design_matrix(x,knots,3).toarray()[:,1:]
X=np.column_stack([np.ones(len(d)),spline,g,spline*g.to_numpy()[:,None]])
y=(d.L2SCA_C/d.L2SCA_S).to_numpy()
b=np.linalg.lstsq(X,y,rcond=None)[0]
levels,inv=np.unique(d.exact_text_cluster_id,return_inverse=True)
scores=np.zeros((len(levels),len(b)))
np.add.at(scores,inv,X*(y-X@b)[:,None])
H=np.linalg.inv(X.T@X)
V=H@scores.T@scores@H*(len(levels)/(len(levels)-1))*((len(y)-1)/(len(y)-len(b)))
c=np.r_[np.zeros(1+spline.shape[1]),1.,spline.mean(axis=0)]
est=c@b;se=np.sqrt(c@V@c)
assert abs(est-.10784047344355911)<1e-10 and abs(se-.04689792627108647)<1e-10
save(pd.DataFrame([dict(n=len(y),clusters=len(levels),estimate=est,se=se,lo=est-norm.ppf(.975)*se,hi=est+norm.ppf(.975)*se,p=2*norm.sf(abs(est/se)))]),'length_only')
