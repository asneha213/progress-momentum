# Figure 3 subgoal panels: condition resource choices on the selected parent goal before
# comparing rate environments.
"""Observed fMRI subgoal choices conditional on parent goal; paired rate panels."""
from pathlib import Path
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/manuscript_progress_rate_fmri'
SUBJECTS=sorted(set(range(10,43))-{22,23,27,40})
CONFIGS=[('G','SH','Glass','Spaceship',0),('M','SH','Metal','Spaceship',0),
         ('S','BR','Stone','Observatory',1),('C','HO','Concrete','House',2)]
rows=[]
valid_trials=set()
for sid in SUBJECTS:
    folder,=(ROOT/'fmri/subject_data').glob(f'scan_{sid:03d}_*')
    for run in range(1,7):
        with (folder/f'sub-{sid}_run-{run}_data.pkl').open('rb') as f:
            data=pickle.load(f)
        for block,trials in data['GoalSwitching'].items():
            for key,t in trials.items():
                if not key.startswith('trial_') or t.get('goal_completion',False):continue
                if t.get('goal_selected') not in ['SH','BR','HO'] or t.get('resource_selected') not in ['G','M','S','C']:continue
                valid_trials.add((sid,run,block,key))
                for resource,goal,*_ in CONFIGS:
                    if t['goal_selected']!=goal:continue
                    collected,required=t['goal_progress_pre'][goal][resource]
                    assert required==3
                    if collected not in [0,1,2]:continue
                    rows.append(dict(subject_id=sid,run=run,block=block,trial=key,resource=resource,goal=goal,
                                     block_type=int(t['block_type']),progress=collected,
                                     selected=int(t['resource_selected']==resource)))
df=pd.DataFrame(rows)
assert not df.duplicated(['subject_id','run','block','trial','resource']).any()
# Summarize within participant first; unavailable progress cells remain missing rather than
# becoming zero probabilities.
cells=df.groupby(['subject_id','resource','goal','block_type','progress']).selected.agg(['mean','size']).reset_index().rename(columns={'mean':'probability','size':'n_trials'})
cells.to_csv(OUT/'subgoal_participant_cells.csv',index=False)
# Use participant bootstrap resamples, preserving each participant's dependent conditions.
rng=np.random.default_rng(20261210);idx=rng.integers(0,len(SUBJECTS),(10000,len(SUBJECTS)))
colors=['#007F86','#7861B3','#CC7136'];names=['Spaceship','Observatory','House']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':14,'axes.labelsize':14,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999','axes.linewidth':.7,
 'xtick.color':'#444444','ytick.color':'#444444','svg.fonttype':'none','pdf.fonttype':42})
fig=plt.figure(figsize=(14,3.6))
outer=fig.add_gridspec(1,4,left=.065,right=.985,bottom=.20,top=.70,wspace=.28)
handles=[Line2D([0],[0],color=c,lw=2,marker='o',ms=4,label=n+'-favored blocks') for c,n in zip(colors,names)]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,1),ncol=3,frameon=False,fontsize=13)
x=np.arange(3);summary=[]
for col,(resource,goal,name,parent,match) in enumerate(CONFIGS):
    pair=outer[col].subgridspec(1,2,wspace=.10);axes=[]
    for rate in range(2):
        ax=fig.add_subplot(pair[rate]);axes.append(ax)
        for env in range(3):
            b=env+3*rate
            a=cells[(cells.resource==resource)&(cells.block_type==b)].pivot(index='subject_id',columns='progress',values='probability').reindex(index=SUBJECTS,columns=x).to_numpy()
            m=np.nanmean(a,axis=0);sampled=a[idx]
            with np.errstate(invalid='ignore',divide='ignore'):
                boots=np.nansum(sampled,axis=1)/np.sum(np.isfinite(sampled),axis=1)
            lo,hi=np.nanpercentile(boots,[2.5,97.5],axis=0)
            ax.fill_between(x,lo,hi,color=colors[env],alpha=.085,lw=0)
            ax.plot(x,m,color=colors[env],lw=2.4 if env==match else 1.4,marker='o',ms=4,
                    markeredgecolor='white',markeredgewidth=.5)
            for p in x:summary.append(dict(resource=resource,goal=goal,block_type=b,progress=int(p),mean=m[p],lo=lo[p],hi=hi[p],n_subjects=int(np.isfinite(a[:,p]).sum())))
        ax.set_xlim(-.12,2.12);ax.set_ylim(0,1);ax.set_xticks(x);ax.set_yticks([0,.25,.5,.75,1])
        ax.grid(axis='y',color='#ECEEEF',lw=.6);ax.set_axisbelow(True);ax.tick_params(length=3,width=.6)
        ax.set_title(['High rate','Low rate'][rate],pad=10)
        if rate or col:ax.tick_params(labelleft=False)
    center=(axes[0].get_position().x0+axes[1].get_position().x1)/2
    fig.text(center,.85,name,ha='center',fontsize=16)
    fig.text(center,.79,parent,ha='center',fontsize=13,color='#555555')
    fig.text(center,.065,name+' progress',ha='center',fontsize=14)
fig.text(.012,.45,'Subgoal selection probability',ha='center',va='center',rotation=90,fontsize=15)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'fmri_subgoal_progress_paired_environments.{ext}',dpi=220,facecolor='white')
pd.DataFrame(summary).to_csv(OUT/'subgoal_figure_summary.csv',index=False)
meta=dict(n_subjects=len(SUBJECTS),subjects=SUBJECTS,n_valid_recorded_goal_and_resource_choices=len(valid_trials),
 n_unique_trials_contributing=len(df[['subject_id','run','block','trial']].drop_duplicates()),
 configurations=[dict(resource=r,goal=g) for r,g,*_ in CONFIGS],
 progress='Pre-choice collected resources, 0–2 of 3; completed subgoals excluded.',
 denominator='Recorded valid resource selections conditional on the chosen parent goal and incomplete candidate subgoal, per participant/block/progress cell.',
 uncertainty='10000 participant bootstrap resamples; pointwise percentile 95% CIs; missing cells omitted.',
 min_participants_per_cell=min(s['n_subjects'] for s in summary),max_participants_per_cell=max(s['n_subjects'] for s in summary))
(OUT/'subgoal_provenance.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2))
