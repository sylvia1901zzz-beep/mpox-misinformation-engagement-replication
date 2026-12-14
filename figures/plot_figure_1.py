"""Recreate a Figure 1 forest plot from the archived rank-biserial statistics."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[1]
d=pd.read_csv(r/'reference'/'RQ1_rank.csv')
names=['Average word length','Lexical density','RTTR','Mean sentence length','Clauses per sentence','Flesch Reading Ease','New Dale-Chall','Polarity','Absolute polarity','Subjectivity']
lookup=dict(zip(['average_word_length','lexical_density','rttr','mean_sentence_length','clauses_per_sentence','flesch_reading_ease','new_dale_chall','polarity','absolute_polarity','subjectivity'],names))
fig,ax=plt.subplots(figsize=(8,5.5))
for i,row in enumerate(d.itertuples(index=False)):
 x=row.rank_biserial_r; ax.errorbar(x,i,xerr=[[x-row.rank_biserial_ci_low],[row.rank_biserial_ci_high-x]],fmt='o',color='#275784',mfc='#275784' if row.q<.05 else 'white',capsize=3)
ax.set_yticks(range(len(d)),[lookup[f] for f in d.feature]);ax.invert_yaxis();ax.axvline(0,ls='--',color='gray');ax.set_xlabel('Rank-biserial correlation (misinformation minus factual information)')
fig.tight_layout();out=r/'results'/'figures';out.mkdir(parents=True,exist_ok=True)
for ext in ('png','pdf','svg'):fig.savefig(out/f'figure_1.{ext}',dpi=300)
plt.close(fig)
