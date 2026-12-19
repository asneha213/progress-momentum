# Figure 3 overview: summarize observed goal choices and paired rate effects. Participant
# summaries are the units used to quantify uncertainty.
"""Manuscript Figure 3A/B: observed fMRI choice proportions and paired rate effect."""
from pathlib import Path
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/manuscript_progress_rate_fmri'
SUBJECTS=sorted(set(range(10,43))-{22,23,27,40})
GOALS=['SH','BR','HO'];NAMES=['Spaceship','Observatory','House']
COLORS=['#007F86','#7861B3','#CC7136']
rows=[]
for sid in SUBJECTS:
    folder,=(ROOT/'fmri/subject_data').glob(f'scan_{sid:03d}_*')
    for run in range(1,7):
        with (folder/f'sub-{sid}_run-{run}_data.pkl').open('rb') as f:data=pickle.load(f)
        for block,trials in data['GoalSwitching'].items():
            for key,t in trials.items():
                if not key.startswith('trial_') or t.get('goal_completion',False):continue
                if t.get('goal_selected') not in GOALS:continue
                rows.append(dict(subject_id=sid,run=run,block=block,trial=key,
                                 block_type=int(t['block_type']),choice=t['goal_selected']))
df=pd.DataFrame(rows)
assert set(df.subject_id) == set(SUBJECTS)
assert not df.duplicated(['subject_id','run','block','trial']).any()

# Include zero-choice cells so unselected goals remain in each participant denominator.
index=pd.MultiIndex.from_product([SUBJECTS,range(6),GOALS],names=['subject_id','block_type','choice'])
counts=df.groupby(['subject_id','block_type','choice']).size().reindex(index,fill_value=0)
props=(counts/counts.groupby(level=['subject_id','block_type']).transform('sum')).rename('probability').reset_index()
assert np.allclose(props.groupby(['subject_id','block_type']).probability.sum(),1)
props.to_csv(OUT/'goal_selection_overview_participant_cells.csv',index=False)
df['rate']=df.block_type//3
df['dominant_selected']=[g==GOALS[b%3] for g,b in zip(df.choice,df.block_type)]
paired=df.groupby(['subject_id','rate']).dominant_selected.mean().unstack().reindex(SUBJECTS).to_numpy()
assert paired.shape==(len(SUBJECTS),2) and np.isfinite(paired).all()
pd.DataFrame(paired,index=SUBJECTS,columns=['high','low']).rename_axis('subject_id').to_csv(OUT/'dominant_goal_paired_participants.csv')
# Resample participants, retaining paired conditions within each resampled participant.
rng=np.random.default_rng(20261210);idx=rng.integers(0,len(SUBJECTS),(10000,len(SUBJECTS)))
def estimate(a):
    m=a.mean(axis=0);lo,hi=np.percentile(a[idx].mean(axis=1),[2.5,97.5],axis=0)
    return m,lo,hi
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':15,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999','axes.linewidth':.7,
 'xtick.color':'#444444','ytick.color':'#444444','svg.fonttype':'none','pdf.fonttype':42})
fig=plt.figure(figsize=(14,3.6))
gs=fig.add_gridspec(1,3,left=.065,right=.975,bottom=.20,top=.72,width_ratios=[1,1,.88],wspace=.42)
axes=[fig.add_subplot(gs[i]) for i in range(3)]
fig.text(.36,.955,'A. Goal selection across rate environments',ha='center',fontsize=16,weight='bold')
fig.text(.846,.955,'B. Dominant goal selection',ha='center',fontsize=16,weight='bold')
handles=[Patch(facecolor=c,edgecolor='none',label=n) for c,n in zip(COLORS,NAMES)]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.36,.91),ncol=3,frameon=False,fontsize=14)
summary=[]
for rate,ax in enumerate(axes[:2]):
    for choice,(g,c) in enumerate(zip(GOALS,COLORS)):
        for env in range(3):
            a=props[(props.choice==g)&(props.block_type==env+3*rate)].set_index('subject_id').probability.reindex(SUBJECTS).to_numpy()
            m,lo,hi=estimate(a)
            position=env+(choice-1)*.23
            ax.bar(position,m,width=.21,color=c,edgecolor='white',linewidth=.6,zorder=3)
            ax.errorbar(position,m,yerr=[[m-lo],[hi-m]],fmt='none',ecolor='#26384B',
                        elinewidth=1.25,capsize=3,capthick=1.1,zorder=4)
            summary.append(dict(rate=rate,environment=GOALS[env],choice=g,mean=float(m),lo=float(lo),hi=float(hi)))
    ax.set_title(['High rate','Low rate'][rate],fontsize=15,pad=12)
    ax.set_xlim(-.45,2.45);ax.set_xticks(range(3),NAMES,fontsize=13)
    ax.set_xlabel('Favored goal',labelpad=10)
    if rate:ax.tick_params(labelleft=False)
axes[0].set_ylabel('Goal selection probability',labelpad=9)
ax=axes[2]
for a in paired:
    ax.plot([0,1],a,color='#A7AFB8',alpha=.45,lw=.85,zorder=1)
    ax.scatter([0,1],a,color='#A7AFB8',s=10,alpha=.6,zorder=2,edgecolors='none')
m,lo,hi=estimate(paired)
ax.plot([0,1],m,color='#26384B',lw=2.4,zorder=4)
ax.errorbar([0,1],m,yerr=[m-lo,hi-m],fmt='o',color='#26384B',ms=8,elinewidth=2.4,
            capsize=5,capthick=1.8,markeredgecolor='white',markeredgewidth=1,zorder=5)
ax.set_xlim(-.35,1.35);ax.set_xticks([0,1],['High rate','Low rate'])
ax.set_ylabel('Selection probability',labelpad=10)
for ax in axes:
    ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1]);ax.grid(axis='y',color='#ECEEEF',lw=.6)
    ax.set_axisbelow(True);ax.tick_params(length=3,width=.6)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'fmri_goal_selection_overview.{ext}',dpi=220,facecolor='white')
pd.DataFrame(summary).to_csv(OUT/'goal_selection_overview_summary.csv',index=False)
dm,dl,dh=estimate(paired[:,0]-paired[:,1])
# Save denominators and uncertainty definitions next to the plotted values for auditing.
meta=dict(n_subjects=len(SUBJECTS),n_choices=len(df),source='Raw recorded scanner choices, six runs, same sample and exclusions as Figure 3C.',
 panel_a='Within-participant goal selection proportions per block type, including zero-selection cells.',
 panel_b='Within-participant dominant goal selection proportions, pooling valid recorded trials across environments within high and low conditions.',
 uncertainty='10000 participant bootstrap resamples; percentile pointwise 95% confidence intervals.',
 high_mean=float(m[0]),low_mean=float(m[1]),paired_difference=float(dm),paired_difference_ci=[float(dl),float(dh)])
(OUT/'goal_selection_overview_provenance.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2))
