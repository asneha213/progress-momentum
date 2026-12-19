# Figure 3 pooled statistical analysis, despite the test_ filename: fit a shared rate effect
# with goal-specific nuisance terms and participant-clustered uncertainty.
"""Joint fMRI subgoal-choice fit: shared rate slope, goal-specific nuisance terms.
Participant-clustered covariance aggregates scores across ALL goals before
forming the sandwich, rather than treating goal-specific fits as independent.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize,check_grad
from scipy.special import logsumexp
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures/subgoal_rate_adjusted_fmri'
rows=json.loads((OUT/'trials.json').read_text())
CONFIG={'SH':{'G':3,'M':3},'BR':{'G':2,'C':1,'S':3},'HO':{'C':3,'M':2,'S':1}}
subjects=sorted({r['subject'] for r in rows});blocks=[];allnames=['rate_per_10pp'];offset=1
for goal,req in CONFIG.items():
 data=[r for r in rows if r['goal']==goal];resources=list(req)
 names=['rate_per_10pp','previous_resource']+[f'progress:{r}:{n}' for r in resources for n in range(1,req[r])]
 names += [f'preference:{s}:{r}' for s in subjects for r in resources[1:]]
 names += [f'{v}:{r}' for v in ['full_rate','full_rate_sq','remaining_rate','goal_progress'] for r in resources[1:]]
 n=len(data);k=len(resources);X=np.zeros((n,k,len(names)));valid=np.zeros((n,k),bool);Y=np.zeros((n,k))
 for i,row in enumerate(data):
  for j,r in enumerate(resources):
   if r not in row['active']:continue
   valid[i,j]=True;Y[i,j]=r==row['selected']
   v={'rate_per_10pp':row['rates'][r]/.1,'previous_resource':float(row['prev']==r),f'progress:{r}:{row["progress"][r]}':1,f'preference:{row["subject"]}:{r}':1,
      f'full_rate:{r}':(row['full_rate']-.5)/.1,f'full_rate_sq:{r}':((row['full_rate']-.5)/.1)**2,
      f'remaining_rate:{r}':(row['remaining_rate']-.5)/.1,f'goal_progress:{r}':row['goal_progress']}
   X[i,j]=[v.get(nm,0) for nm in names]
 # Check rank after removing choice-set means, because a common shift across alternatives is not
 # identifiable.
 Z=(X-(X.sum(axis=1)/valid.sum(axis=1)[:,None])[:,None,:])[valid]
 keep=[]
 for j in range(len(names)):
  if np.linalg.matrix_rank(Z[:,keep+[j]])>len(keep):keep.append(j)
 X=X[:,:,keep];names=[names[j] for j in keep]
 # Index zero is the shared rate coefficient; remaining parameters belong to this goal.
 ids=np.r_[0,np.arange(offset,offset+len(names)-1)];offset+=len(names)-1
 allnames += [goal+':'+nm for nm in names[1:]]
 assert np.all(Y.sum(axis=1)==1) and np.all(valid.sum(axis=1)>=2)
 blocks.append(dict(goal=goal,X=X,Y=Y,valid=valid,ids=ids,subjects=np.array([r['subject'] for r in data])))
N=len(rows);P=offset;G=len(subjects)

def run(strength):
 penalty=np.array([strength if ':preference:' in nm else 0 for nm in allnames])
 def obj(beta):
  loss=.5*np.sum(penalty*beta**2);grad=penalty*beta
  for block in blocks:
   X,Y,valid,ids=[block[k] for k in ['X','Y','valid','ids']]
   u=X@beta[ids];u[~valid]=-np.inf;lp=u-logsumexp(u,axis=1)[:,None];prob=np.exp(lp)
   loss-=lp[Y.astype(bool)].sum();grad[ids]+=np.einsum('nk,nkp->p',prob-Y,X)
  return loss,grad

 start=np.zeros(P);base,grad=obj(start);eps=1e-5
 for j in [0,1,P//2,P-1]:
  step=np.zeros(P);step[j]=eps
  num=(obj(start+step)[0]-obj(start-step)[0])/(2*eps)
  assert np.isclose(num,grad[j],rtol=1e-5,atol=1e-5),(j,num,grad[j])
 opt=minimize(obj,start,jac=True,method='BFGS',options={'gtol':1e-5,'maxiter':1000})
 b=opt.x;gradient=np.max(np.abs(obj(b)[1]));assert gradient<1e-3
 H=np.diag(penalty);S=np.zeros((G,P))
 for block in blocks:
  X,Y,valid,ids=[block[k] for k in ['X','Y','valid','ids']]
  u=X@b[ids];u[~valid]=-np.inf;prob=np.exp(u-logsumexp(u,axis=1)[:,None]);assert np.allclose(prob.sum(axis=1),1)
  mean=np.einsum('nk,nkp->np',prob,X)
  Hb=np.einsum('nk,nkp,nkq->pq',prob,X,X)-mean.T@mean
  H[np.ix_(ids,ids)]+=Hb
  scores=np.einsum('nk,nkp->np',Y-prob,X)
  for si,s in enumerate(subjects):S[si,ids]+=scores[block['subjects']==s].sum(axis=0)
 # Form clustered covariance after summing each participant's scores across goals.
 inv=np.linalg.inv(H);cov=inv@(S.T@S)@inv*G/(G-1)*(N-1)/(N-P)
 se=np.sqrt(np.diag(cov));stat=b[0]/se[0];p=2*t.sf(abs(stat),G-1);critical=t.ppf(.975,G-1)
 result=dict(penalty=strength,trials=N,participants=G,parameters=P,beta=float(b[0]),se=float(se[0]),t=float(stat),df=G-1,p_two_sided=float(p),odds_ratio=float(np.exp(b[0])),ci=np.exp(b[0]+np.array([-1,1])*critical*se[0]).tolist(),max_gradient=float(gradient),optimizer_success=bool(opt.success))
 if strength==.01:
  pd.DataFrame(dict(term=allnames,coefficient=b,cluster_se=se)).to_csv(OUT/'pooled_coefficients.csv',index=False)
  np.savez_compressed(OUT/'pooled_fit_for_margins.npz',beta=b,cov=cov,names=np.array(allnames),**{f'{block["goal"]}_{key}':block[key] for block in blocks for key in ['X','valid','ids','subjects']})
 print(json.dumps(result),flush=True)
 return result
# Save the primary fit and repeat with weaker/stronger nuisance penalties as a sensitivity
# check.
results=[run(.01),run(.001),run(.1)]
(OUT/'pooled_results.json').write_text(json.dumps(dict(primary=results[0],regularization_sensitivity=results[1:],
 model='Shared subgoal success-rate slope across goals, goal-specific progress/history/parent-rate controls and goal-by-participant resource preferences. Same choice sets and controls as prior adjusted analyses.',
 inference='Joint participant-clustered sandwich: participant scores summed across all three goals before outer products. t with participant count minus one degrees of freedom; two-sided test with finite-sample correction. Weak ridge only for nuisance preferences.',
 interpretation='Exploratory pooled common-slope association conditional on chosen goal; not proof of an effect in every goal or independence from all learning history.'),indent=2))
