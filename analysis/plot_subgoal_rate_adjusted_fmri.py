# Conditional-choice analysis: each trial contributes a choice among available resources.
# Resource alternatives within one choice are not independent binary observations.
"""Exploratory conditional subgoal-choice model of recorded fMRI behavior.

Choice sets are unfinished resources of the already selected goal. One
multinomial observation per recorded choice, not independent binary options.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import pickle,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import t as tdist
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/subgoal_rate_adjusted_fmri';OUT.mkdir(exist_ok=True)
SUBJECTS=sorted(set(range(10,43))-{22,23,27,40})
CONFIG={'SH':{'G':3,'M':3},'BR':{'G':2,'C':1,'S':3},'HO':{'C':3,'M':2,'S':1}}
rows=[];excluded={}
for sid in SUBJECTS:
 folder,=(ROOT/'fmri/subject_data').glob(f'scan_{sid:03d}_*')
 for run in range(1,7):
  d=pickle.load((folder/f'sub-{sid}_run-{run}_data.pkl').open('rb'));prev=None
  for block,trials in d['GoalSwitching'].items():
   for key,tr in trials.items():
    if not key.startswith('trial_'):continue
    selected=tr.get('resource_selected');oldprev=prev
    if selected in ['G','M','S','C']:prev=selected
    goal=tr.get('goal_selected')
    if tr.get('goal_completion',False) or goal not in CONFIG:continue
    gp=tr['goal_progress_pre'][goal];req=CONFIG[goal]
    active=[r for r in req if gp[r][0]<gp[r][1]]
    reason='included'
    if selected not in active:reason='selected resource not unfinished in chosen goal, or missing'
    elif len(active)<2:reason='only one unfinished resource'
    excluded[reason]=excluded.get(reason,0)+1
    if reason!='included':continue
    remaining={r:gp[r][1]-gp[r][0] for r in req}
    full_rate=sum(req.values())/sum(req[r]/tr[r+'_prob'] for r in req)
    remaining_rate=sum(remaining.values())/sum(remaining[r]/tr[r+'_prob'] for r in req)
    rows.append(dict(subject=sid,run=run,block=block,trial=key,goal=goal,selected=selected,active=active,
       progress={r:gp[r][0] for r in req},rates={r:tr[r+'_prob'] for r in req},prev=oldprev,
       full_rate=full_rate,remaining_rate=remaining_rate,goal_progress=sum(gp[r][0] for r in req)/6))
(OUT/'trials.json').write_text(json.dumps(rows))

def fit(goal,adjusted):
 data=[r for r in rows if r['goal']==goal];resources=list(CONFIG[goal]);subs=sorted({r['subject'] for r in data})

 names=['rate_per_10pp','previous_resource']
 names += [f'progress:{r}:{n}' for r in resources for n in range(1,CONFIG[goal][r])]
 names += [f'preference:{s}:{r}' for s in subs for r in resources[1:]]
 if adjusted:
  names += [f'{v}:{r}' for v in ['full_rate','full_rate_sq','remaining_rate','goal_progress'] for r in resources[1:]]
 n=len(data);k=len(resources);p=len(names);X=np.zeros((n,k,p));valid=np.zeros((n,k),bool);Y=np.zeros((n,k));sid=np.array([r['subject'] for r in data])
 for i,row in enumerate(data):
  for j,r in enumerate(resources):
   if r not in row['active']:continue
   valid[i,j]=True;Y[i,j]=r==row['selected']
   vals={'rate_per_10pp':row['rates'][r]/.1,'previous_resource':float(row['prev']==r)}
   vals.update({f'progress:{r}:{row["progress"][r]}':1,f'preference:{row["subject"]}:{r}':1})
   if adjusted:
    vals.update({f'full_rate:{r}':(row['full_rate']-.5)/.1,
                 f'full_rate_sq:{r}':((row['full_rate']-.5)/.1)**2,
                 f'remaining_rate:{r}':(row['remaining_rate']-.5)/.1,
                 f'goal_progress:{r}':row['goal_progress']})
   X[i,j]=[vals.get(name,0) for name in names]

 centered=X-(X.sum(axis=1)/valid.sum(axis=1)[:,None])[:,None,:]
 Z=centered[valid];keep=np.any(np.abs(Z)>1e-12,axis=0)
 X=X[:,:,keep];Z=Z[:,keep];names=[nm for nm,ok in zip(names,keep) if ok];p=len(names)
 rank=np.linalg.matrix_rank(Z)
 dropped=[]
 if rank<p:


  independent=[]
  for j in range(p):
   if np.linalg.matrix_rank(Z[:,independent+[j]])>len(independent):independent.append(j)
   else:dropped.append(names[j])
  X=X[:,:,independent];Z=Z[:,independent];names=[names[j] for j in independent];p=len(names);rank=p
 penalty=np.array([.01 if name.startswith('preference:') else 0. for name in names])
 def obj(beta):
  u=np.einsum('nkp,p->nk',X,beta);u[~valid]=-np.inf
  lp=u-logsumexp(u,axis=1)[:,None];prob=np.exp(lp)
  loss=-lp[Y.astype(bool)].sum();grad=np.einsum('nk,nkp->p',prob-Y,X)
  return loss+.5*np.sum(penalty*beta**2),grad+penalty*beta
 opt=minimize(obj,np.zeros(p),jac=True,method='BFGS',options={'gtol':1e-5,'maxiter':1000})
 beta=opt.x;gradmax=np.max(np.abs(obj(beta)[1]))
 if gradmax>1e-3:raise RuntimeError((goal,opt.message,gradmax))
 u=np.einsum('nkp,p->nk',X,beta);u[~valid]=-np.inf
 prob=np.exp(u-logsumexp(u,axis=1)[:,None]);mean=np.einsum('nk,nkp->np',prob,X)
 H=np.einsum('nk,nkp,nkq->pq',prob,X,X)-mean.T@mean
 scores=np.einsum('nk,nkp->np',Y-prob,X)
 S=np.array([scores[sid==s].sum(axis=0) for s in subs]);bread=np.linalg.inv(H+np.diag(penalty))
 cov=bread@(S.T@S)@bread *len(subs)/(len(subs)-1)*(n-1)/(n-p)
 se=np.sqrt(np.maximum(np.diag(cov),0));crit=tdist.ppf(.975,len(subs)-1)
 b=beta[0];err=crit*se[0]
 result=dict(goal=goal,adjusted=adjusted,trials=n,participants=len(subs),parameters=p,rank=int(rank),redundant_terms=dropped,
  beta_rate=b,se_rate=se[0],odds_ratio=np.exp(b),ci_low=np.exp(b-err),ci_high=np.exp(b+err),
  gradient_max=gradmax,converged=bool(opt.success),hessian_condition=np.linalg.cond(H+np.diag(penalty)),
  design_condition=np.linalg.cond(Z),max_abs_coefficient=np.max(np.abs(beta)))
 pd.DataFrame({'term':names,'coefficient':beta,'cluster_se':se}).to_csv(OUT/f'{goal}_{"adjusted" if adjusted else "base"}_coefficients.csv',index=False)
 print(json.dumps(result),flush=True)
 return result
results=[fit(g,a) for g in CONFIG for a in [False,True]]
(OUT/'results.json').write_text(json.dumps(dict(results=results,exclusions=excluded,
 method='Multinomial conditional choice likelihood within each trial, stratified by chosen goal. Participant-by-resource preferences (weak ridge penalty 0.01 to stabilize separation), resource-specific categorical progress, previous resource choice. Adjusted model adds resource interactions with full-goal harmonic success rate (linear and quadratic), remaining-goal harmonic success rate, and overall goal progress. Shared trial-level terms cancel from conditional likelihood.',
 rate_definition='Success probabilities from recorded task environment, not participant-inferred rates. Full-goal rate = total requirements / sum(requirements / resource probability); remaining-goal rate replaces requirements by remaining resources.',
 uncertainty='Participant-clustered sandwich SE using penalized Hessian; finite-sample correction; t critical value with participants-1 df.',
 limitations='Exploratory conditional association, not independent experimental manipulation. Excludes choices outside unfinished subgoals and one-option trials; goal-selection effects not estimated. Functional-form assumptions and unmeasured learning history remain.'),indent=2))
