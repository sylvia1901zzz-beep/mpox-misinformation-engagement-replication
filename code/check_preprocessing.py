"""Audit the archived preprocessing ledger against final membership and cluster partitions.
This checks the saved ledger; it is not the missing original raw-text preprocessing program."""
from pathlib import Path
import pandas as pd
import re
root=Path(__file__).resolve().parents[1]
a=pd.read_csv(root/'inputs'/'analysis.csv')
p=pd.read_csv(root/'inputs'/'preprocessing'/'preprocessed_july.csv',keep_default_na=False)
assert len(p)==3034 and p.number.is_unique
assert p.loc[p.analysis_keep_preliminary.astype(int)==1,'number'].tolist()==a.number.tolist()
assert len(a)==3033 and a.number.is_unique
s=p.set_index('number').loc[a.number].reset_index()
assert (s.information_type.astype(int).to_numpy()==a.information_type.to_numpy()).all()
def partition(col):
 z=pd.DataFrame({'x':col,'y':a.account_proxy_id})
 return z.groupby('x').y.nunique().max()==1 and z.groupby('y').x.nunique().max()==1
proxy=s[['user created at','user description','user location','user is verified']].astype(str).apply(lambda x:x.str.strip().str.lower()).agg('|'.join,axis=1)
assert partition(proxy)
z=pd.DataFrame({'x':s.normalized_text,'y':a.exact_text_cluster_id})
assert z.groupby('x').y.nunique().max()==1 and z.groupby('y').x.nunique().max()==1
news=re.compile(r'\b(?:news(?:room|paper|desk|channel|agency|network)?|journalis(?:t|m)|reporter|correspondent|editor(?:ial)?|broadcast(?:er|ing)?|newspaper|television|tv station|radio station|press association|media outlet|wire service|local media|breaking news|news anchor|news station)\b',re.I)
inst=re.compile(r'\b(?:health department|department of health|public health (?:agency|dept|department)|health agency|government (?:agency|dept|department)|official (?:account|page)|public hospital|medical center|university (?:hospital|research|press)|research institute|national health service|public health service|center for disease control)\b',re.I)
synd=re.compile(r'(wordpress|dlvr|ifttt|socialflow|socialnewsdesk|buffer|hootsuite|sprout|zapier|newsdesk|tweetdeck|feedly)',re.I)
bio=s['user description'].map(lambda x:bool(news.search(x) or inst.search(x))).astype(int)
client=s.source.map(lambda x:bool(synd.search(x))).astype(int)
assert (bio.to_numpy()==a.bioflag.to_numpy()).all()
assert (client.to_numpy()==a.clientflag.to_numpy()).all()
raw=s.text_raw.str.split().str.len()
out=root/'results'; out.mkdir(exist_ok=True)
table=[]
for group,mask in [('misinformation',a.information_type==1), ('factual',a.information_type==0), ('all',a.information_type.notna())]:
 for kind,x in [('raw',raw),('lexical',a.lexical_word_count)]:
  table.append(dict(group=group,length=kind,n=int(mask.sum()),mean=x[mask].mean(),sd=x[mask].std()))
pd.DataFrame(table).to_csv(out/'sample_lengths.csv',index=False)
print('Archived ledger membership, labels, grouping partitions and source flags verified.')
