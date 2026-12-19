# Figure 3 source-data stage: construct observed-choice summaries and export the audited cells
# reused by paired-environment plots. These curves do not require fitted model values.
"""Observed scanner choices: progress x experimental rate condition, no model values.
Run from any directory. Writes PNG/SVG figures, cell counts, and provenance JSON.
"""
from pathlib import Path
import json
import pickle
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures/manuscript_progress_rate_fmri'
OUT.mkdir(parents=True, exist_ok=True)
SUBJECTS = sorted(set(range(10, 43)) - {22, 23, 27, 40})
GOALS = ['SH', 'BR', 'HO']
NAMES = ['Spaceship', 'Observatory', 'House']
COLORS = ['#007F86', '#D56A36']
rows, sources, rate_records = [], [], []
missing_choice = completion = 0
for sid in SUBJECTS:
    folder, = (ROOT / 'fmri/subject_data').glob(f'scan_{sid:03d}_*')
    for run in range(1, 7):
        path = folder / f'sub-{sid}_run-{run}_data.pkl'
        sources.append({'path': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        with path.open('rb') as f:
            data = pickle.load(f)
        for block, trials in data['GoalSwitching'].items():
            for key, trial in trials.items():
                if not key.startswith('trial_'):
                    continue
                rate_records.append({'block_type': int(trial['block_type']), **{r: trial.get(r+'_prob') for r in ['G','M','C','S']}})
                if trial.get('goal_selected') not in GOALS:
                    missing_choice += 1
                    continue
                if trial.get('goal_completion', False):
                    completion += 1
                    continue
                record = dict(subject_id=sid, run=run, block=block, trial=key,
                              block_type=int(trial['block_type']), choice=trial['goal_selected'])
                for g in GOALS:
                    progress = trial['goal_progress_pre'][g]
                    assert sum(v[1] for v in progress.values()) == 6
                    record[g] = sum(v[0] for v in progress.values())
                rows.append(record)
rates = pd.DataFrame(rate_records).drop_duplicates().sort_values('block_type')
rates.to_csv(OUT/'experimental_resource_rates.csv',index=False)
print('Experimental resource rates:', rates.to_string(index=False))
df = pd.DataFrame(rows)
assert not df.duplicated(['subject_id','run','block','trial']).any()
assert set(df.subject_id) == set(SUBJECTS)
assert set(df.block_type) == set(range(6))
long = df.melt(id_vars=['subject_id','run','block','trial','block_type','choice'], value_vars=GOALS, var_name='goal', value_name='progress')
long = long[long.progress.between(0,5)].copy()
long['selected'] = (long.goal == long.choice).astype(int)
cells = long.groupby(['subject_id','goal','block_type','progress']).selected.agg(['mean','size']).reset_index().rename(columns={'mean':'probability','size':'n_trials'})
cells.to_csv(OUT/'participant_cells.csv', index=False)

rng = np.random.default_rng(20261210)
boot_index = rng.integers(0, len(SUBJECTS), (10000, len(SUBJECTS)))
arrays = {}
for g in GOALS:
    for b in range(6):
        arrays[g,b] = cells[(cells.goal==g)&(cells.block_type==b)].pivot(index='subject_id', columns='progress', values='probability').reindex(index=SUBJECTS, columns=range(6)).to_numpy()

def estimate(a):
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.nanmean(a,axis=0)
        sampled = a[boot_index]
        boots = np.nansum(sampled,axis=1)/np.sum(np.isfinite(sampled),axis=1)
    lo, hi = np.nanpercentile(boots,[2.5,97.5],axis=0)
    return mean, lo, hi

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
    'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#777777','axes.linewidth':.7,'xtick.color':'#444444',
    'ytick.color':'#444444','svg.fonttype':'none','savefig.facecolor':'white'})
x = np.arange(6)
summary=[]
def curve(ax,g,b):
    a=arrays[g,b]; m,lo,hi=estimate(a); color=COLORS[b//3]
    ax.fill_between(x,lo,hi,color=color,alpha=.13,linewidth=0)
    ax.plot(x,m,color=color,lw=1.7,marker='o' if b<3 else 's',ms=4,
            linestyle='-' if b<3 else '--',markeredgecolor='white',markeredgewidth=.5)
    for p in x:
        summary.append(dict(goal=g,block_type=b,progress=int(p),mean=m[p],lo=lo[p],hi=hi[p],n_subjects=int(np.isfinite(a[:,p]).sum())))

def style(ax, diff=False):
    ax.set_xlim(-.15,5.15); ax.set_xticks(x)
    ax.set_axisbelow(True); ax.grid(axis='y',color='#ECEEEF',lw=.6)
    ax.tick_params(length=3,width=.6)
    if not diff:
        ax.set_ylim(0,1); ax.set_yticks([0,.25,.5,.75,1])

def legend(fig,y):
    handles=[Line2D([0],[0],color=c,lw=1.7,marker=m,ms=4,linestyle=ls,label=label)
             for c,m,ls,label in zip(COLORS,['o','s'],['-','--'],['High-rate block condition','Low-rate block condition'])]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,y),ncol=2,frameon=False,fontsize=10)

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=220)
    fig.savefig(OUT/f'{name}.svg')
    plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(10.2,6.6),gridspec_kw={'height_ratios':[1.3,1]})
fig.subplots_adjust(left=.095,right=.98,bottom=.20,top=.79,hspace=.28,wspace=.22)
fig.text(.095,.96,'Goal selection by progress and rate condition',fontsize=15,weight='bold')
fig.text(.095,.92,f'Recorded choices during fMRI · {len(SUBJECTS)} participants · each goal shown in its own favored blocks',fontsize=10,color='#555555')
legend(fig,.895)
contrasts=[]
for j,g in enumerate(GOALS):
    ax=axes[0,j];curve(ax,g,j);curve(ax,g,j+3);style(ax)
    ax.set_title(NAMES[j],pad=9);ax.tick_params(labelbottom=False)
    a=arrays[g,j]-arrays[g,j+3]
    m,lo,hi=estimate(a); ax=axes[1,j];style(ax,True)
    ax.axhline(0,color='#777777',lw=.8,zorder=1)
    ax.fill_between(x,100*lo,100*hi,color='#586477',alpha=.15,linewidth=0)
    ax.plot(x,100*m,'o-',color='#34445C',lw=1.6,ms=4)
    ax.set_ylim(-30,45);ax.set_yticks([-20,0,20,40]);ax.set_xlabel('Progress (resources collected)')
    for p in x:
        contrasts.append(dict(goal=g,progress=int(p),difference=m[p],lo=lo[p],hi=hi[p],n_paired=int(np.isfinite(a[:,p]).sum())))
    if j:
        axes[0,j].tick_params(labelleft=False);axes[1,j].tick_params(labelleft=False)
axes[0,0].set_ylabel('Goal selection probability')
axes[1,0].set_ylabel('High − low\n(percentage points)')
fig.text(.025,.80,'A',weight='bold',fontsize=14);fig.text(.025,.46,'B',weight='bold',fontsize=14)
fig.text(.095,.055,'Means across participants; shading: pointwise 95% participant-bootstrap CIs.\nRate labels denote experimental block conditions; alternative-goal rates also change.',fontsize=9,color='#555555',linespacing=1.6)
save(fig,'fmri_progress_rate_main')

fig,axes=plt.subplots(3,3,figsize=(10.2,8.5),sharex=True,sharey=True)
fig.subplots_adjust(left=.17,right=.98,bottom=.16,top=.81,hspace=.22,wspace=.12)
fig.text(.13,.96,'Progress dependence across all rate environments',fontsize=15,weight='bold')
fig.text(.13,.925,f'Recorded choices during fMRI · {len(SUBJECTS)} participants · columns identify the goal being selected',fontsize=10,color='#555555')
legend(fig,.895)
for row in range(3):
    for col,g in enumerate(GOALS):
        ax=axes[row,col];curve(ax,g,row);curve(ax,g,row+3);style(ax)
        if row==0:ax.set_title(NAMES[col],pad=10)
        if col==0:ax.set_ylabel(f'{NAMES[row]}-favored\nblocks',labelpad=12)
        if row==2:ax.set_xlabel('Progress (resources collected)')
fig.text(.025,.49,'Goal selection probability',rotation=90,va='center',fontsize=11)
fig.text(.13,.045,'Means across participants; shading: pointwise 95% participant-bootstrap CIs.\nHigh/low labels refer to the block’s favored goal, not necessarily the goal in the column.',fontsize=9,color='#555555',linespacing=1.6)
save(fig,'fmri_progress_rate_full_grid')
pd.DataFrame(summary).drop_duplicates().to_csv(OUT/'figure_summary.csv',index=False)
pd.DataFrame(contrasts).to_csv(OUT/'paired_contrasts.csv',index=False)
metadata=dict(subjects=SUBJECTS,n_subjects=len(SUBJECTS),n_recorded_valid_noncompletion_choices=len(df),
    missing_or_invalid_choices_excluded=missing_choice,recorded_completion_trials_excluded=completion,
    source='Raw sub-*_run-*_data.pkl scanner records, six runs per participant; no simulated or reconstructed trials.',
    progress='Sum of collected resources for each candidate goal before choice. All goals require six resources; plot 0–5 only.',
    conditions={'0':'SH-high','1':'OB-high','2':'HO-high','3':'SH-low','4':'OB-low','5':'HO-low'},
    estimator='Equal-weight participant means of within-participant choice proportions in each goal/block/progress cell; absent cells remain missing.',
    uncertainty='10000 bootstrap resamples of participants; percentile pointwise 95% CIs; paired differences computed before resampling.',
    caveat='Descriptive conditioning on attained progress; not an isolated causal effect of progress or a fitted continuous-rate effect. Both focal and alternative rates vary across block conditions.',
    sources=sources)
(OUT/'provenance.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps({k:v for k,v in metadata.items() if k!='sources'},indent=2))
print('Participant cell coverage:',pd.DataFrame(summary).n_subjects.min(),pd.DataFrame(summary).n_subjects.max())
print('Paired coverage:',pd.DataFrame(contrasts).n_paired.min(),pd.DataFrame(contrasts).n_paired.max())
print('Output:',OUT)
