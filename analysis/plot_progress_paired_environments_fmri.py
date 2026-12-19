# Figure 3 goal panels: read the participant cells produced by
# plot_manuscript_progress_rate_fmri.py, then compare paired block environments within each
# goal.
"""Compare all block environments within each goal; uses audited participant cells.
First run plot_manuscript_progress_rate_fmri.py to regenerate source data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/manuscript_progress_rate_fmri'
cells=pd.read_csv(OUT/'participant_cells.csv')
subjects=sorted(cells.subject_id.unique())
assert subjects==sorted(set(range(10,43))-{22,23,27,40})
goals=['SH','BR','HO'];names=['Spaceship','Observatory','House']
colors=['#007F86','#7861B3','#CC7136']
rng=np.random.default_rng(20261210)
idx=rng.integers(0,len(subjects),(10000,len(subjects)))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':15,'axes.labelsize':14,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999','axes.linewidth':.7,
    'xtick.color':'#444444','ytick.color':'#444444','svg.fonttype':'none'})
fig=plt.figure(figsize=(14,3.6))
outer=fig.add_gridspec(1,3,left=.065,right=.985,bottom=.20,top=.73,wspace=.26)
axes=np.empty((2,3),dtype=object)
for col in range(3):
    pair=outer[col].subgridspec(1,2,wspace=.10)
    for row in range(2):
        axes[row,col]=fig.add_subplot(pair[row])
    left=axes[0,col].get_position().x0
    right=axes[1,col].get_position().x1
    fig.text((left+right)/2,.855,names[col],ha='center',va='center',fontsize=16)
    fig.text((left+right)/2,.065,names[col]+' progress',ha='center',fontsize=14)

handles=[Line2D([0],[0],color=c,lw=2,marker='o',ms=4,label=n+'-favored blocks') for c,n in zip(colors,names)]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,1.0),ncol=3,frameon=False,fontsize=13)
x=np.arange(6)
for row in range(2):
    for col,g in enumerate(goals):
        ax=axes[row,col]
        for env in range(3):
            b=env+3*row
            a=cells[(cells.goal==g)&(cells.block_type==b)].pivot(index='subject_id',columns='progress',values='probability').reindex(index=subjects,columns=x).to_numpy()
            m=np.nanmean(a,axis=0); sampled=a[idx]
            boots=np.nansum(sampled,axis=1)/np.sum(np.isfinite(sampled),axis=1)
            lo,hi=np.nanpercentile(boots,[2.5,97.5],axis=0)
            ax.fill_between(x,lo,hi,color=colors[env],alpha=.085,lw=0,zorder=1)
            ax.plot(x,m,color=colors[env],lw=2.4 if env==col else 1.4,marker='o',ms=4,
                    markeredgecolor='white',markeredgewidth=.5,zorder=4 if env==col else 3)
        ax.set_xlim(-.18,5.18);ax.set_ylim(0,1);ax.set_xticks(x);ax.set_yticks([0,.25,.5,.75,1])
        ax.grid(axis='y',color='#ECEEEF',lw=.6);ax.set_axisbelow(True);ax.tick_params(length=3,width=.6)
        ax.set_title(['High rate','Low rate'][row],pad=10,fontsize=14)
        if row==1 or col>0: ax.tick_params(labelleft=False)
fig.text(.012,.465,'Goal selection probability',ha='center',va='center',rotation=90,fontsize=15)
for ext in ['png','svg','pdf']:
    fig.savefig(OUT/f'fmri_progress_paired_environments.{ext}',dpi=220,facecolor='white')
print(OUT/'fmri_progress_paired_environments.png')
