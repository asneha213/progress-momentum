# Figure 3 adjusted margins: vary the candidate rate covariate while holding other observed
# covariates fixed. The resulting contrasts differ from raw low/high block averages.
"""Adjusted predictive margins, not observed block-condition means.

Change each candidate resource's rate column alone to 0.4 or 0.6, holding
parent-rate controls and all other covariates at their observed values.
Average candidates within choice, choices within participant, then participants.
These are conditional statistical contrasts, not realizable rate manipulations
that preserve the deterministically related parent-rate summaries.
"""
from pathlib import Path
import numpy as np,json
from scipy.special import logsumexp
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures/subgoal_rate_adjusted_fmri'
d=np.load(OUT/'pooled_fit_for_margins.npz');b=d['beta'];cov=d['cov'];P=len(b)
subjects=sorted(set(d['SH_subjects']));totals={s:sum((d[g+'_subjects']==s).sum() for g in ['SH','BR','HO']) for s in subjects}
means=[];grads=[];individual=[]
# Change one candidate rate at a time and average over eligible candidates, trials, and
# participants.
for rate in [.4,.6]:
 mean=0.;grad=np.zeros(P);person={s:0. for s in subjects}
 for goal in ['SH','BR','HO']:
  X=d[goal+'_X'];valid=d[goal+'_valid'];ids=d[goal+'_ids'];sid=d[goal+'_subjects']
  weights=np.array([1/len(subjects)/totals[s] for s in sid])/valid.sum(axis=1)
  for j in range(valid.shape[1]):
   eligible=valid[:,j];xx=X[eligible].copy();vv=valid[eligible];xx[:,j,0]=rate/.1
   u=xx@b[ids];u[~vv]=-np.inf;prob=np.exp(u-logsumexp(u,axis=1)[:,None]);pj=prob[:,j]
   mean+=np.sum(weights[eligible]*pj)
   for subject in subjects:
    select=sid[eligible]==subject
    person[subject]+=float(np.sum(weights[eligible][select]*pj[select])*len(subjects))
   dx=pj[:,None]*(xx[:,j,:]-np.einsum('nk,nkp->np',prob,xx))
   grad[ids]+=np.sum(weights[eligible,None]*dx,axis=0)
 means.append(mean);grads.append(grad);individual.append([person[s] for s in subjects])
# Propagate the fitted clustered coefficient covariance to predicted probabilities via the delta
# method.
means=np.array(means);grads=np.array(grads);vc=grads@cov@grads.T;se=np.sqrt(np.diag(vc));crit=t.ppf(.975,len(subjects)-1)
delta=means[1]-means[0];ds=np.sqrt(np.array([-1,1])@vc@np.array([-1,1]))
result=dict(subjects=[int(s) for s in subjects],participant_probabilities=np.array(individual).T.tolist(),rates=[.4,.6],probabilities=means.tolist(),ci_low=(means-crit*se).tolist(),ci_high=(means+crit*se).tolist(),difference=float(delta),difference_ci=(delta+np.array([-1,1])*crit*ds).tolist(),p_margin=float(2*t.sf(abs(delta/ds),len(subjects)-1)),
 interpretation='Model-adjusted probabilities holding goal-rate covariates and other candidate rates fixed. These are statistical partial predictions, not observed low/high block means or a physically independent manipulation.',weighting='Equal candidate weight within trial; equal trial weight within participant; equal participant weight.',uncertainty='Delta method using joint participant-clustered coefficient covariance; t with participant count minus one degrees of freedom.')
(OUT/'pooled_low_high_margins.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
