import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu
from scipy.stats import false_discovery_control
def multipletests(p,alpha=.05,method="fdr_bh"):
 q=false_discovery_control(p);return q<alpha,q,None,None
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'inputs'/'analysis.csv'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
FEATURES=['average_word_length','lexical_density','rttr','mean_sentence_length','clauses_per_sentence','flesch_reading_ease','new_dale_chall','polarity','absolute_polarity','subjectivity']
DIMS={'average_word_length':'Lexical complexity','lexical_density':'Lexical complexity','rttr':'Lexical complexity','mean_sentence_length':'Syntactic complexity','clauses_per_sentence':'Syntactic complexity','flesch_reading_ease':'Readability','new_dale_chall':'Readability','polarity':'Sentiment','absolute_polarity':'Sentiment','subjectivity':'Sentiment'}
df=pd.read_csv(DATA,low_memory=False);rng=np.random.default_rng(20260705);B=3000;rows=[];boots={}
for f in FEATURES:
 a=pd.to_numeric(df.loc[df.information_type==1,f],errors='coerce').dropna().to_numpy();b=pd.to_numeric(df.loc[df.information_type==0,f],errors='coerce').dropna().to_numpy();u,p=mannwhitneyu(a,b,alternative='two-sided',method='asymptotic');r=2*u/(len(a)*len(b))-1
 boot=np.empty(B)
 for i in range(B):
  x=a[rng.integers(0,len(a),len(a))];y=b[rng.integers(0,len(b),len(b))];ub=mannwhitneyu(x,y,alternative='two-sided',method='asymptotic').statistic;boot[i]=2*ub/(len(x)*len(y))-1
 boots[f]=boot
 rows.append({'dimension':DIMS[f],'feature':f,'misinformation_n':len(a),'misinformation_mean':a.mean(),'misinformation_sd':a.std(ddof=1),'misinformation_median':np.median(a),'misinformation_q1':np.quantile(a,.25),'misinformation_q3':np.quantile(a,.75),'factual_n':len(b),'factual_mean':b.mean(),'factual_sd':b.std(ddof=1),'factual_median':np.median(b),'factual_q1':np.quantile(b,.25),'factual_q3':np.quantile(b,.75),'mann_whitney_u':u,'raw_p':p,'rank_biserial_r':r,'rank_biserial_ci_low':np.quantile(boot,.025),'rank_biserial_ci_high':np.quantile(boot,.975)})
res=pd.DataFrame(rows);res['fdr_adjusted_p']=multipletests(res.raw_p,method='fdr_bh')[1];res['fdr_reject']=res.fdr_adjusted_p<.05
res.to_csv(OUT/'rq1_final_fdr_bootstrap_ci.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(OUT/'rq1_rank_biserial_bootstrap_3000.npz',**boots)
print(res[['feature','rank_biserial_r','rank_biserial_ci_low','rank_biserial_ci_high','fdr_adjusted_p']].to_string(index=False))
