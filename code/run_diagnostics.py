"""Recompute S5, S9 RTTR, S14 agreement, sample/cluster counts and word length–readability correlation."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import mannwhitneyu, norm, fisher_exact, pearsonr, spearmanr
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1]; IN=ROOT/'inputs'; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
d=pd.read_csv(IN/'analysis.csv').merge(pd.read_csv(IN/'extra_counts.csv'),on='number',validate='one_to_one')
a=(pd.to_datetime(d.created_at)-pd.to_datetime(d['user created at'])).dt.total_seconds()/86400
d['age_days']=a; d['verified']=d['user is verified'].astype(int)
g=d.information_type.to_numpy(); n=len(g); ones=np.ones(n)
assert (n,g.sum(),d.exact_text_cluster_id.nunique(),d.account_proxy_id.nunique())==(3033,1069,2397,2266)
rows=[]
for f in ['followers count','age_days','verified','has_url','hashtag_count','mention_count','bioflag','clientflag','word_count','lexical_word_count']:
    x=d.loc[g==1,f];y=d.loc[g==0,f]
    binary=f in ('verified','has_url','bioflag','clientflag')
    p=fisher_exact([[x.sum(),len(x)-x.sum()],[y.sum(),len(y)-y.sum()]]).pvalue if binary else mannwhitneyu(x,y,alternative='two-sided').pvalue
    rows.append(dict(characteristic=f,mis_mean=x.mean(),fact_mean=y.mean(),mis_median=x.median(),fact_median=y.median(),mis_n=len(x),fact_n=len(y),p=p))
pd.DataFrame(rows).to_csv(OUT/'source_descriptives.csv',index=False)
t=pd.read_csv(IN/'rttr_analysis_input.csv'); w=t.lexical_word_count.to_numpy(); g=t.information_type.to_numpy(); r=t.rttr.to_numpy(); cl=t.exact_text_cluster_id.to_numpy()
assert np.allclose(r,t.lexical_unique_word_count/np.sqrt(w))
x=np.log(w); knots=np.r_[[x.min()]*4,np.median(x),[x.max()]*4]; S=BSpline.design_matrix(x,knots,3).toarray()[:,1:]
def ols(X,y,cl,c):
    b=np.linalg.lstsq(X,y,rcond=None)[0];res=y-X@b;lev,inv=np.unique(cl,return_inverse=True); scores=np.zeros((len(lev),X.shape[1]));np.add.at(scores,inv,X*res[:,None]); H=np.linalg.inv(X.T@X)
    V=H@scores.T@scores@H*len(lev)/(len(lev)-1)*(len(y)-1)/(len(y)-len(b));est=c@b;se=np.sqrt(c@V@c);return dict(estimate=est,se=se,lo=est-norm.ppf(.975)*se,hi=est+norm.ppf(.975)*se,p=2*norm.sf(abs(est/se)))
X=np.column_stack([ones,S,g,g[:,None]*S]); c=np.r_[np.zeros(1+S.shape[1]),1.,S.mean(0)]
raw=r[g==1].mean()-r[g==0].mean();spline=ols(X,r,cl,c)
mask=np.isin(w,np.intersect1d(w[g==0],w[g==1])); Fe=pd.get_dummies(w[mask],drop_first=True,dtype=float)
XX=np.column_stack([np.ones(mask.sum()),g[mask],Fe]); c=np.r_[0.,1.,np.zeros(Fe.shape[1])]
fe=ols(XX,r[mask],cl[mask],c)
Xp=np.column_stack([ones,S]);pred=Xp@np.linalg.lstsq(Xp,r,rcond=None)[0];r2=1-((r-pred)**2).sum()/((r-r.mean())**2).sum()
matrix=pd.read_csv(ROOT/'reference'/'submission_tables'/'S14_matrix.csv').iloc[:6,1:7].to_numpy(int)
total=matrix.sum();po=np.trace(matrix)/total;pe=matrix.sum(0)@matrix.sum(1)/total**2
summary={'n':n,'misinformation':int(d.information_type.sum()),'text_clusters':int(d.exact_text_cluster_id.nunique()),'account_proxy_clusters':int(d.account_proxy_id.nunique()),'multi_post_clusters':int((d.account_proxy_id.value_counts()>1).sum()),'posts_in_multi_post_clusters':int(d.account_proxy_id.value_counts().loc[lambda x:x>1].sum()),'largest_proxy_cluster':int(d.account_proxy_id.value_counts().max()),'word_length_FRE_pearson':float(pearsonr(d.average_word_length,d.flesch_reading_ease).statistic),'RTTR':{'raw_difference':raw,'length_pearson':float(pearsonr(w,r).statistic),'length_spearman':float(spearmanr(w,r).statistic),'length_only_R2':r2,'spline':spline,'attenuation_fraction':1-spline['estimate']/raw,'fixed_length':fe},'S14':{'n':int(total),'agreement_n':int(np.trace(matrix)),'agreement':po,'cohen_kappa':(po-pe)/(1-pe)}}
import json
(OUT/'diagnostics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
