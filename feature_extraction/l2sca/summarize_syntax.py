#!/usr/bin/env python3
"""Join L2SCA, retain old values, flag missing denominator, RQ1 full, report final estimates.
Run only after reference verification in extract_syntax.py succeeds."""
from pathlib import Path
import csv,json,hashlib,collections
import numpy as np
from scipy.stats import mannwhitneyu,pearsonr,spearmanr
from scipy.stats import false_discovery_control
import argparse
ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True);ap.add_argument('--input',type=Path,required=True);args=ap.parse_args()
ROOT=args.output.resolve();BASE=args.input.resolve()
raw=list(csv.DictReader(open(ROOT/'l2sca_3033_official_equivalent_raw.csv',encoding='utf-8-sig',newline='')))
base=list(csv.DictReader(open(BASE,encoding='utf-8-sig',newline='')))
assert len(raw)==len(base)==3033
NAMES={r['Filename']:r for r in raw}
newfields=list(base[0].keys())+['old_spacy_mean_sentence_length','old_spacy_clauses_per_sentence']+['L2SCA_'+k.replace('/','_per_') for k in list(raw[0].keys()) if k!='Filename']+['L2SCA_qc_flags']
new=[]
for r in base:
 key=f'tweet_{int(r["number"]):06d}.txt'; l=NAMES[key];x=r.copy()
 x['old_spacy_mean_sentence_length']=r['mean_sentence_length'];x['old_spacy_clauses_per_sentence']=r['clauses_per_sentence'];flags=[]
 for k,val in l.items():
  if k!='Filename':x['L2SCA_'+k.replace('/','_per_')]=val
 w=int(l['W']);s=int(l['S']);c=int(l['C']);t=int(l['T'])
 if w<=0:flags.append('W_ZERO')
 if s<=0:flags.append('S_ZERO_UNDEFINED_C/S_MLS')
 if c<=0:flags.append('C_ZERO_MLC_UNDEFINED')
 if t<=0:flags.append('T_ZERO_MLT_UNDEFINED')
 if s>0:
  assert abs(float(l['C/S'])-c/s)<=.000051,(key,l)
  assert abs(float(l['MLS'])-w/s)<=.000051,(key,l)
 x['mean_sentence_length']=l['MLS'] if s>0 else ''
 x['clauses_per_sentence']=l['C/S'] if s>0 else ''
 x['L2SCA_qc_flags']=';'.join(flags)
 new.append(x)
for col in ('mean_sentence_length','clauses_per_sentence'):
 vals=np.array([float(r[col]) if r[col] not in ('',None) else np.nan for r in new])
 z=(vals-np.nanmean(vals))/np.nanstd(vals,ddof=1)
 for r,v in zip(new,z):r['z_'+col]='' if not np.isfinite(v) else str(v)
with (ROOT/'full_data_3033_L2SCA_model_ready.csv').open('w',newline='',encoding='utf-8-sig') as f:
 writer=csv.DictWriter(f,fieldnames=newfields,extrasaction='ignore');writer.writeheader();writer.writerows(new)
subset={str(i):[r for r in new if r['information_type']==str(i)] for i in (1,0)}
summary={}
for g,rs in [('all',new),('misinformation',subset['1']),('factual',subset['0'])]:
 row={'N':len(rs),'W_ZERO':sum('W_ZERO' in r['L2SCA_qc_flags'] for r in rs),'S_ZERO':sum('S_ZERO' in r['L2SCA_qc_flags'] for r in rs),'C_ZERO':sum('C_ZERO' in r['L2SCA_qc_flags'] for r in rs),'T_ZERO':sum('T_ZERO' in r['L2SCA_qc_flags'] for r in rs)}
 for k in ['mean_sentence_length','clauses_per_sentence','old_spacy_mean_sentence_length','old_spacy_clauses_per_sentence']:
  v=np.array([float(r[k]) for r in rs if r[k] not in ('',None)],dtype=float)
  row[k+'_n']=len(v);row[k+'_mean']=float(np.mean(v)) if len(v) else None
  row[k+'_median']=float(np.median(v)) if len(v) else None
  row[k+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
 summary[g]=row
open(ROOT/'full_l2sca_qc_descriptives.json','w').write(json.dumps(summary,ensure_ascii=False,indent=2))
with (ROOT/'full_l2sca_qc_descriptives.csv').open('w',encoding='utf-8-sig',newline='') as f:
 fields=['group']+list(summary['all'].keys());w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for k,v in summary.items():w.writerow({'group':k,**v})
# RQ1: original 10-indicator family, 3000 percentile bootstrap rank-biserial CIs
FEATURES=['average_word_length','lexical_density','rttr','mean_sentence_length','clauses_per_sentence','flesch_reading_ease','new_dale_chall','polarity','absolute_polarity','subjectivity']
DIMS={x:('Syntactic complexity' if x in ('mean_sentence_length','clauses_per_sentence') else 'Lexical complexity' if x in ('average_word_length','lexical_density','rttr') else 'Readability' if x in ('flesch_reading_ease','new_dale_chall') else 'Sentiment') for x in FEATURES}
rs=[]; rng=np.random.default_rng(20260705);B=3000
for fn in FEATURES:
 a=np.array([float(r[fn]) for r in subset['1'] if r[fn] not in ('',None)]);b=np.array([float(r[fn]) for r in subset['0'] if r[fn] not in ('',None)])
 u,p=mannwhitneyu(a,b,alternative='two-sided',method='asymptotic');rb=2*u/(len(a)*len(b))-1
 boot=np.empty(B)
 for i in range(B):
  ai=a[rng.integers(len(a),size=len(a))];bi=b[rng.integers(len(b),size=len(b))];uu=mannwhitneyu(ai,bi,alternative='two-sided',method='asymptotic').statistic;boot[i]=2*uu/(len(ai)*len(bi))-1
 rs.append(dict(dimension=DIMS[fn],feature=fn,misinformation_n=len(a),misinformation_mean=a.mean(),misinformation_sd=a.std(ddof=1),misinformation_median=np.median(a),factual_n=len(b),factual_mean=b.mean(),factual_sd=b.std(ddof=1),factual_median=np.median(b),mann_whitney_u=u,raw_p=p,rank_biserial_r=rb,rank_biserial_ci_low=np.quantile(boot,.025),rank_biserial_ci_high=np.quantile(boot,.975)))
ps=false_discovery_control([r['raw_p'] for r in rs])
for r,p in zip(rs,ps):r.update(fdr_adjusted_p=p,fdr_reject=p<.05)
with (ROOT/'rq1_L2SCA_3033_full10_FDR_bootstrap.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
print('JOIN, QC, RQ1 DONE; summary:',summary,flush=True)
print('RQ1 new syntax:',[r for r in rs if r['feature'] in ('mean_sentence_length','clauses_per_sentence')],flush=True)
