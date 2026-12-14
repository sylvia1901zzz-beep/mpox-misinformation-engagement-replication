from pathlib import Path
import csv
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

out = Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True,'savefig.facecolor':'white'})
features=['Average word length','Lexical density','Clauses per sentence','Flesch Reading Ease','Polarity','Subjectivity']
# S2: normalized text cluster bootstrap (NOT account proxy bootstrap, S4).
# Columns: feature, condition, estimate, BC lower, BC upper, BH FDR p.
import pandas as pd
data=pd.read_csv(out/'figure_2_data.csv')
rows=[tuple(row) for row in data.itertuples(index=False,name=None)]
out=out.parent/'results'/'figures';out.mkdir(parents=True,exist_ok=True)
fig=plt.figure(figsize=(9.1,5.9),facecolor='white')
ax=fig.add_axes([.275,.265,.585,.665]); p_ax=fig.add_axes([.877,.265,.098,.665],sharey=ax)
colors=['#1f77b4','#ff7f0e']; markers=['o','s']
for feature,t,est,lo,hi,p in rows:
    y=5-features.index(feature)+(.16 if t==0 else -.16)
    ax.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt=markers[t],color=colors[t],ecolor=colors[t],markersize=6.5,markeredgewidth=1.45,markerfacecolor=colors[t] if p<.05 else 'white',elinewidth=1.5,capsize=3,capthick=1.25,zorder=3)
    p_ax.text(.55,y,f'{p:.3f}'[1:],ha='center',va='center',fontsize=10.2,color='#202020',fontweight='semibold' if p<.05 else 'normal')
ax.set_xlim(-6.15,2.25);ax.set_ylim(-.52,5.52);ax.set_xticks([-6,-4,-2,0,2]);ax.set_yticks(range(6),features[::-1]);ax.tick_params(axis='y',length=0,pad=11,labelsize=10.5);ax.tick_params(axis='x',length=4,pad=6,labelsize=10)
ax.set_axisbelow(True);ax.grid(axis='x',color='#dedede',linewidth=.75);ax.axvline(0,color='#777777',ls=(0,(4,3)),lw=1.0,zorder=2)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#555555');ax.spines['bottom'].set_linewidth(.85)
p_ax.set_axis_off();p_ax.text(.55,1.035,r'$p_{\mathrm{FDR}}$',transform=p_ax.transAxes,ha='center',va='bottom',fontsize=11.5)
fig.text(.5675,.187,'Conditional indirect association\n(expected retweet count difference)',ha='center',va='center',fontsize=10.5,linespacing=1.2)
handles=[Line2D([],[],marker=markers[t],color=colors[t],markerfacecolor=colors[t],markeredgewidth=0,linestyle='None',markersize=7,label=label) for t,label in enumerate(['Factual information condition (t = 0)','Misinformation condition (t = 1)'])]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.098),ncol=2,frameon=False,fontsize=9.7,handletextpad=.55,columnspacing=2.0)
fig.text(.5,.037,r'Filled markers: $p_{\mathrm{FDR}} < .05$; open markers: $p_{\mathrm{FDR}} \geq .05$',ha='center',va='center',fontsize=9.7)
for ext in ['png','pdf','svg']:
    fig.savefig(out/f'figure_2.{ext}',dpi=600)
plt.close(fig)
with Image.open(out/'figure_2.png') as im:
    im.convert('RGB').save(out/'figure_2.tif',compression='tiff_lzw',dpi=(600,600))
