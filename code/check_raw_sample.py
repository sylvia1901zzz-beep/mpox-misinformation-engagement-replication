"""Verify sample construction using the provider's July CSV (acquired separately)."""
import argparse
from pathlib import Path
import pandas as pd
ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path);x=ap.parse_args()
d=pd.read_csv(x.csv,keep_default_na=False);assert len(d)==5787
assert d.ternary_class.value_counts().to_dict()=={9:2753,0:1965,1:1069}
s=d[d.ternary_class.isin([0,1])]
flag=s.text.str.match(r'^RT\s*@',case=False)
print('Explicit retweet candidates:',int(flag.sum()))
# Historical exclusion was the one explicit RT@user: record. Verify against archived membership.
p=pd.read_csv(Path(__file__).resolve().parents[1]/'inputs'/'analysis.csv')
excluded=s[~s.number.isin(p.number)]
assert len(excluded)==1 and excluded.ternary_class.iloc[0]==0 and excluded.text.str.match(r'^RT\s*@',case=False).all()
assert set(s.number)-set(excluded.number)==set(p.number)
assert s.set_index('number').loc[p.number,'ternary_class'].tolist()==p.information_type.tolist()
print('Original counts, retained labels and the single explicit retweet exclusion verified.')
