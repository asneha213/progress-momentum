#!/usr/bin/env python3
# Table 1 participant analysis: compare candidate neural signals against a common task baseline
# using nested run-level ridge cross-validation and percent-signal-change responses.
"""Common-task single-signal encoding with PSC and nested run-level ridge CV.

Primary group metric: participant log(MSE_model / MSE_task_baseline).
All epochs, leave-one-run-out, within-session and cross-session evaluations.
"""
import compare_common_controls_loro as common
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from scipy import stats

ANALYSIS='common_task_encoding_nested_cv_v2_manuscript'
SIGNALS={'momentum':('momentum_learn_alt_goal','chosen_goal_value'),
         'momentum_with_pers_subgoal':('momentum_with_pers_subgoal','chosen_goal_value'),
         'momentum_with_pros_subgoal':('momentum_with_pros_subgoal','chosen_goal_value'),
         'progress':('progress','chosen_goal_value'),
         'td_persistence':('td_persistence','chosen_goal_value'),
         'retrospective':('retrospective','chosen_goal_value'),
         'prospective':('prospective','chosen_goal_value'),
         'rate':('momentum_learn_alt_goal','chosen_goal_progress_rate')}
TASK_NAMES=['epoch_goal','epoch_action','epoch_outcome','recorded_completion','unrecorded_trial_interval']
CONTROL_NAMES=TASK_NAMES+['target_support_'+e for e in common.EPOCHS]
SCHEMES=['loro','within_session','cross_session']
LAMBDAS=[0.,1e-4,1e-3,.01,.1,1.,10.]


def session_for_run(run):return 1 if run<=3 else 2


def psc_response(y,keep):
    """Fixed per-run mean-intensity calibration, not response-SD normalization."""
    mean=float(np.mean(y[keep]))
    if not np.isfinite(mean) or mean<=1e-8:raise ValueError('PSC requires a positive finite run mean')
    return 100*(y/mean-1),mean


# Define train/test run membership for each evaluation scheme.
def outer_folds(runs,schemes):
    if sorted(r['run'] for r in runs)!=list(range(1,7)):raise ValueError('All six runs are required for session comparisons')
    for scheme in schemes:
        if scheme=='cross_session':
            for session in [1,2]:
                yield scheme,f'session-{session}',[r for r in runs if r['session']!=session],[r for r in runs if r['session']==session]
        else:
            for held in runs:
                train=[r for r in runs if r['run']!=held['run'] and (scheme=='loro' or r['session']==held['session'])]
                yield scheme,f'run-{held["run"]}',train,[held]


def target_events(data,frames,run):
    indexed={}
    for model,frame in frames.items():
        f=frame.loc[frame.run_num==run].copy();f['local_block']=f.block_num.astype(int)%6
        if f.duplicated(['local_block','trial_num']).any():raise ValueError('Duplicate replay keys')
        indexed[model]=f.set_index(['local_block','trial_num'])
    rows=[];excluded={};start=float(data['run_start_time'])
    for bid in sorted(data['GoalSwitching'],key=int):
        block=data['GoalSwitching'][bid]
        for number in sorted(int(k.split('_')[1]) for k in block if k.startswith('trial_')):
            t=block[f'trial_{number}'];reason=common.target_exclusion(t)
            if reason is not None:excluded[reason]=excluded.get(reason,0)+1;continue
            key=(int(bid)%6,number)
            if any(key not in f.index for f in indexed.values()):raise ValueError(f'Missing replay trial: {run}/{key}')
            replayed={m:f.loc[key] for m,f in indexed.items()}
            for epoch in common.EPOCHS:
                onset=t.get(epoch+'_onset_time')
                if onset is None:continue
                duration=2.25 if epoch=='outcome' else t.get('probe_rt' if epoch=='goal' else 'action_rt')
                if duration is None:
                    end=t.get('goal_probe_end_time' if epoch=='goal' else 'action_end_time')
                    duration=end-onset if end is not None else None
                if duration is None or not np.isfinite(duration) or duration<0:raise ValueError('Invalid event duration')
                for signal,(model,variable) in SIGNALS.items():
                    column=f'{variable}_at_{epoch}_onset_time'
                    value=float(replayed[model][column])
                    if not np.isfinite(value):raise ValueError(f'Nonfinite target: {signal}/{run}/{key}/{epoch}')
                    rows.append(dict(signal=signal,epoch=epoch,local_block=key[0],trial_num=number,
                        onset=float(onset)-start,duration=float(duration),modulation=value))
    events=pd.DataFrame(rows)
    if events.empty:raise ValueError('No valid target events')
    return events,excluded


def prepare_subject(a,sid):
    frames=common.replay_models(a,sid);runs=[];qc=[];reference=None
    root=a.out/'designs'/f'sub-{sid:03d}';root.mkdir(parents=True)
    for run in a.runs:
        print(f'Subject {sid}, run {run}: extracting BOLD and building common task designs',flush=True)
        paths=common.paths(a,sid,run)
        y,nvox,reference,tr=common.extract_signal(paths['bold'],a.roi_center,a.roi_radius,reference)
        if not np.isclose(tr,a.tr,atol=1e-4):raise ValueError('BOLD TR mismatch')
        confounds=pd.read_csv(paths['confounds'],sep='\t')
        if len(confounds)!=len(y):raise ValueError('Confound/BOLD length mismatch')
        _,keep=common.confound_data(confounds,a.fd_threshold,include_regressors=False)
        if keep.sum()<a.min_scans:raise ValueError('Too few retained scans')
        with paths['behavior'].open('rb') as stream:data=pickle.load(stream)
        if int(data.get('session',session_for_run(run)))!=session_for_run(run):raise ValueError('Behavioral session/run mismatch')
        task,gaps=common.task_events(data)
        task=[r for r in task if r[0] in TASK_NAMES]
        events,excluded=target_events(data,frames,run)
        support_events=events.drop_duplicates(['epoch','local_block','trial_num'])
        task += [('target_support_'+r.epoch,r.onset,r.duration,1.,False) for r in support_events.itertuples()]
        controls,_=common.convolve_events(task,len(y),a.tr)
        x=np.column_stack([controls.get(c,np.zeros(len(y))) for c in CONTROL_NAMES])
        target_rows=[(r.signal+'_'+r.epoch,r.onset,r.duration,r.modulation,False) for r in events.itertuples()]
        target_cols,_=common.convolve_events(target_rows,len(y),a.tr)
        keys=list(itertools.product(SIGNALS,common.EPOCHS))
        target=np.column_stack([target_cols[s+'_'+e] for s,e in keys])
        psc,mean=psc_response(y,keep)
        matrix=common.filter_fixed(np.column_stack([psc,x,target]),keep,a.tr,a.high_pass)
        filtered_y=matrix[:,0];filtered_c=matrix[:,1:1+len(CONTROL_NAMES)]
        targets=dict(zip(keys,matrix[:,1+len(CONTROL_NAMES):].T))
        support={e:filtered_c[:,CONTROL_NAMES.index('target_support_'+e)] for e in common.EPOCHS}
        values={(s,e):events.loc[(events.signal==s)&(events.epoch==e),'modulation'].to_numpy(float) for s,e in keys}
        scales=dict(subject_id=sid,run=run,session=session_for_run(run),n_original=len(y),n_retained=int(keep.sum()),
            roi_voxels=nvox,raw_mean=mean,raw_sd=float(y[keep].std()),psc_sd=float(psc[keep].std()),
            filtered_psc_sd=float(filtered_y.std()),unrecorded_trials=gaps)
        qc.append(scales)
        pd.DataFrame(x,columns=CONTROL_NAMES,index=np.arange(len(y))*a.tr).to_csv(root/f'run-{run}_common_raw.csv')
        pd.DataFrame(target,columns=[s+'_'+e for s,e in keys],index=np.arange(len(y))*a.tr).to_csv(root/f'run-{run}_targets_raw.csv')
        pd.DataFrame(matrix,columns=['psc_response']+CONTROL_NAMES+[s+'_'+e for s,e in keys],index=pd.Index(np.flatnonzero(keep),name='scan')).to_csv(root/f'run-{run}_filtered.csv')
        events.to_csv(root/f'run-{run}_target_events.csv',index=False)
        (root/f'run-{run}_event_qc.json').write_text(json.dumps(dict(exclusions=excluded,control_columns=CONTROL_NAMES),indent=2)+'\n')
        runs.append(dict(run=run,session=session_for_run(run),y=filtered_y,common=filtered_c,
            targets=targets,support=support,values=values,scans=np.flatnonzero(keep)))
    return runs,pd.DataFrame(qc)


def build_design(training,testing,signal,epoch):
    xt=np.vstack([r['common'] for r in training]);xv=np.vstack([r['common'] for r in testing]);names=CONTROL_NAMES.copy()
    event_mean=0.;event_sd=1.;target_stats={}
    if signal!='baseline':
        target_epochs=common.EPOCHS if epoch=='joint' else [epoch]
        for target_epoch in target_epochs:
            values=np.concatenate([r['values'][signal,target_epoch] for r in training])
            event_mean=float(values.mean());event_sd=float(values.std(ddof=1)) if len(values)>1 else 0.
            name='target_'+target_epoch if epoch=='joint' else 'target'
            target_stats[name]=dict(event_mean=event_mean,event_sd=event_sd)
            if np.isfinite(event_sd) and event_sd>1e-12:
                def target(r):return (r['targets'][signal,target_epoch]-event_mean*r['support'][target_epoch])/event_sd
                xt=np.column_stack([xt,np.concatenate([target(r) for r in training])])
                xv=np.column_stack([xv,np.concatenate([target(r) for r in testing])]);names.append(name)
    xt,xv,dropped=common.independent_controls(xt,xv,names)
    return xt,xv,[c for c in names if c not in dropped],dict(event_mean=event_mean,event_sd=event_sd,dropped=dropped,target_stats=target_stats)


def ridge_predict(xt,yt,xv,penalty):
    mean=xt.mean(0);sd=xt.std(0)
    if np.any(sd<=1e-10):raise ValueError('Constant column escaped training rank selection')
    x=(xt-mean)/sd;z=(xv-mean)/sd;ym=float(yt.mean())
    if penalty==0:beta=np.linalg.lstsq(x,yt-ym,rcond=None)[0]
    else:beta=np.linalg.solve(x.T@x+len(yt)*penalty*np.eye(x.shape[1]),x.T@(yt-ym))
    return ym+z@beta,dict(coef=beta,mean=mean,sd=sd,intercept=ym,alpha=len(yt)*penalty)


# Select ridge strength inside the training partition; the outer test run remains held out.
def select_penalty(training,signal,epoch,grid):
    if len(training)<2:raise ValueError('Nested run CV requires at least two outer-training runs')
    errors=np.zeros(len(grid));n=0
    for held in training:
        inner=[r for r in training if r['run']!=held['run']]
        xt,xv,_,_=build_design(inner,[held],signal,epoch);yt=np.concatenate([r['y'] for r in inner]);yv=held['y']
        for j,value in enumerate(grid):
            predicted,_=ridge_predict(xt,yt,xv,value);errors[j]+=np.sum((yv-predicted)**2)
        n+=len(yv)
    mse=errors/n

    tied=np.flatnonzero(np.isclose(mse,mse.min(),rtol=1e-10,atol=1e-12));chosen=int(tied[-1])
    return float(grid[chosen]),mse


# Evaluate each model against the same task baseline on matched held-out responses.
def score_subject(runs,sid,epochs,schemes,grid,output=None):
    scores=[];run_scores=[];coefficients=[];tuning=[]
    for scheme,fold,training,testing in outer_folds(runs,schemes):
        print(f'Subject {sid}: {scheme} {fold}, nested tuning on {[r["run"] for r in training]}',flush=True)
        yt=np.concatenate([r['y'] for r in training]);yv=np.concatenate([r['y'] for r in testing])
        test_ids=[r['run'] for r in testing];train_ids=[r['run'] for r in training]
        response_hash=hashlib.sha256(np.asarray(yv,dtype='<f8').tobytes()+np.asarray([(r['run'],int(s)) for r in testing for s in r['scans']],dtype='<i8').tobytes()).hexdigest()
        for epoch in epochs:
            predictions=dict(run=np.concatenate([np.repeat(r['run'],len(r['y'])) for r in testing]),
                scan=np.concatenate([r['scans'] for r in testing]),observed_psc=yv)
            baseline=None;baseline_runs={}
            for signal in ['baseline']+list(SIGNALS):
                penalty,inner=select_penalty(training,signal,epoch,grid)
                xt,xv,names,normalization=build_design(training,testing,signal,epoch)
                predicted,fit=ridge_predict(xt,yt,xv,penalty)
                sse=float(np.sum((yv-predicted)**2))
                if not np.isfinite(sse) or sse<=1e-20:raise ValueError('Degenerate predictive error')
                if signal=='baseline':baseline=sse
                scores.append(dict(subject_id=sid,scheme=scheme,epoch=epoch,fold_id=fold,model=signal,
                    train_runs=json.dumps(train_ids),test_runs=json.dumps(test_ids),n_train=len(yt),n_test=len(yv),
                    sse=sse,mse=sse/len(yv),baseline_sse=baseline,log_mse_ratio=float(np.log(sse/baseline)),
                    selected_lambda=penalty,effective_alpha=fit['alpha'],design_columns=len(names),
                    target_included=any(n in normalization['target_stats'] for n in names),response_sha256=response_hash))
                predictions[signal]=predicted
                for lam,loss in zip(grid,inner):tuning.append(dict(subject_id=sid,scheme=scheme,epoch=epoch,fold_id=fold,model=signal,penalty_lambda=lam,inner_mse=loss,selected=lam==penalty))
                for j,name in enumerate(names):
                    raw_coef=fit['coef'][j]/fit['sd'][j]
                    event_stats=normalization['target_stats'].get(name,dict(event_mean=0.,event_sd=1.))
                    coefficients.append(dict(subject_id=sid,scheme=scheme,epoch=epoch,fold_id=fold,model=signal,column=name,
                        coefficient_standardized=fit['coef'][j],coefficient_design_units=raw_coef,
                        coefficient_raw_modulation=raw_coef/event_stats['event_sd'] if name in normalization['target_stats'] else np.nan,
                        training_design_mean=fit['mean'][j],training_design_sd=fit['sd'][j],
                        training_event_mean=event_stats['event_mean'],training_event_sd=event_stats['event_sd'],
                        intercept=fit['intercept'],selected_lambda=penalty))
                offset=0
                for r in testing:
                    n=len(r['y']);run_sse=float(np.sum((r['y']-predicted[offset:offset+n])**2));offset+=n
                    if signal=='baseline':baseline_runs[r['run']]=run_sse
                    run_scores.append(dict(subject_id=sid,scheme=scheme,epoch=epoch,fold_id=fold,model=signal,
                        test_run=r['run'],test_session=r['session'],sse=run_sse,baseline_sse=baseline_runs[r['run']],n_test=n))
            if output is not None:pd.DataFrame(predictions).to_csv(output/f'sub-{sid}_{scheme}_{epoch}_{fold}_predictions.csv',index=False)
    return pd.DataFrame(scores),pd.DataFrame(run_scores),pd.DataFrame(coefficients),pd.DataFrame(tuning)


# Reduce fold-level errors to the participant-level metric used for group inference.
def participant_metrics(frame,keys):
    p=frame.groupby(keys,as_index=False).agg(sse=('sse','sum'),baseline_sse=('baseline_sse','sum'),n_scans=('n_test','sum'))
    p['mse']=p.sse/p.n_scans;p['mse_ratio']=p.sse/p.baseline_sse;p['log_mse_ratio']=np.log(p.mse_ratio)
    return p


def summarize(folds,subjects):
    p=participant_metrics(folds,['subject_id','scheme','epoch','model']);summaries=[];tests=[]
    for (scheme,epoch),g in p.groupby(['scheme','epoch']):
        wide=g.pivot(index='subject_id',columns='model',values='log_mse_ratio').reindex(subjects)
        if wide.isna().any().any():raise ValueError('Incomplete paired cohort')
        for model in wide:
            x=wide[model].to_numpy();n=len(x);sem=stats.sem(x) if n>1 else np.nan
            half=stats.t.ppf(.975,n-1)*sem if n>1 else np.nan
            summaries.append(dict(scheme=scheme,epoch=epoch,model=model,n_subjects=n,mean_log_mse_ratio=x.mean(),
                sem_log_mse_ratio=sem,ci_low=x.mean()-half,ci_high=x.mean()+half,geometric_mse_ratio=np.exp(x.mean()),
                mean_psc_mse=g.loc[g.model==model,'mse'].mean()))
        for a,b in itertools.combinations(wide.columns,2):
            delta=(wide[a]-wide[b]).to_numpy()
            if len(delta)<2:t,pvalue=np.nan,np.nan
            elif np.all(np.abs(delta)<1e-12):t,pvalue=0.,1.
            else:t,pvalue=stats.ttest_1samp(delta,0)
            tests.append(dict(scheme=scheme,epoch=epoch,model_a=a,model_b=b,n_subjects=len(delta),
                mean_log_ratio_a_minus_b=delta.mean(),t=t,p=pvalue))
    tests=pd.DataFrame(tests);tests['p_holm_all_comparisons']=np.nan
    valid=tests.p.notna();tests.loc[valid,'p_holm_all_comparisons']=common.holm(tests.loc[valid,'p'])
    return p,pd.DataFrame(summaries),tests


def write_group_outputs(folds,run_scores,qc,coefficients,tuning,subjects,out):
    p,g,t=summarize(folds,subjects)
    session=participant_metrics(run_scores,['subject_id','scheme','epoch','model','test_session'])
    session_group=session.groupby(['scheme','epoch','model','test_session'],as_index=False).agg(
        n_subjects=('subject_id','nunique'),mean_log_mse_ratio=('log_mse_ratio','mean'),mean_psc_mse=('mse','mean'))
    for name,frame in [('fold_scores',folds),('run_scores',run_scores),('run_scaling_qc',qc),('coefficients',coefficients),
        ('inner_cv_scores',tuning),('participant_scores',p),('group_summary',g),('paired_tests',t),
        ('participant_session_scores',session),('group_session_summary',session_group)]:frame.to_csv(out/f'{name}.csv',index=False)
    if set(g.epoch)=={'joint'}:
        g.pivot(index='model',columns='scheme',values='mean_log_mse_ratio').reindex(columns=SCHEMES).to_csv(out/'encoding_table_joint.csv')
    for scheme,sub in g.groupby('scheme'):
        table=sub.pivot(index='model',columns='epoch',values='mean_log_mse_ratio').reindex(columns=[e for e in [*common.EPOCHS,'joint'] if e in set(sub.epoch)])
        table.to_csv(out/f'encoding_table_{scheme}.csv')
        lines=[r'\begin{tabular}{l'+'r'*len(table.columns)+'}',r'\hline','Model & '+' & '.join(e.title() for e in table.columns)+r' \\',r'\hline']
        for model,row in table.iterrows():lines.append(model.replace('_',r'\_')+' & '+' & '.join(f'{v:.6f}' for v in row)+r' \\')
        (out/f'encoding_table_{scheme}.tex').write_text('\n'.join(lines+[r'\hline',r'\end{tabular}'])+'\n')


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--derivatives',type=Path,default=common.SERVER_DERIVATIVES/'fmriprep-23p1p3')
    p.add_argument('--behavior-root',type=Path,default=common.SERVER_PROJECT/'fmri/subject_data')
    p.add_argument('--model-results',type=Path,default=common.SERVER_PROJECT/'analysis/results')
    p.add_argument('--model-code-root',type=Path,default=Path(__file__).resolve().parents[1]/'analysis/src')
    p.add_argument('--out',type=Path,default=common.SERVER_DERIVATIVES/('task_encoding_cv_29_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--subjects',type=int,nargs='+',default=common.SUBJECTS)
    p.add_argument('--epochs',nargs='+',choices=[*common.EPOCHS,'joint'],default=common.EPOCHS)
    p.add_argument('--schemes',nargs='+',choices=SCHEMES,default=SCHEMES)
    p.add_argument('--lambdas',type=float,nargs='+',default=LAMBDAS)
    p.add_argument('--roi-center',type=float,nargs=3,default=[-2,40,-4]);p.add_argument('--roi-radius',type=float,default=5.)
    p.add_argument('--tr',type=float,default=1.12);p.add_argument('--high-pass',type=float,default=1/128)
    p.add_argument('--fd-threshold',type=float,default=.5);p.add_argument('--min-scans',type=int,default=100)
    p.add_argument('--seed',type=int,default=20261216)
    p.add_argument('--subject-only',action='store_true');p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    for name in ['subjects','epochs','schemes','lambdas']:
        if len(getattr(a,name))!=len(set(getattr(a,name))):p.error(f'Duplicate {name}')
    if 'joint' in a.epochs and a.epochs!=['joint']:p.error('Run --epochs joint separately from epoch-specific analyses')
    if set(a.subjects)-set(common.SUBJECTS):p.error('Subjects 22,23,27,40 are excluded')
    if a.subject_only and len(a.subjects)!=1:p.error('--subject-only requires one subject')
    if not np.isfinite([*a.roi_center,a.roi_radius,a.tr,a.high_pass,a.fd_threshold,*a.lambdas]).all() or a.roi_radius<=0 or a.tr<=0 or not 0<=a.high_pass<.5/a.tr or a.fd_threshold<0 or a.min_scans<2 or min(a.lambdas)<0:p.error('Invalid numeric setting')
    a.lambdas=sorted(a.lambdas);a.runs=list(range(1,7));a.models=list(dict.fromkeys(m for m,v in SIGNALS.values()));a.design_root=None
    return a


def code_hashes():return {Path(m.__file__).name:common.digest(m.__file__) for m in [sys.modules[__name__],common]}


OUTPUT_FILES=['fold_scores','run_scores','run_scaling_qc','coefficients','inner_cv_scores']


def main():
    a=parse_args();inputs=common.inventory(a)
    if a.preflight:print(json.dumps(dict(status='inputs present',subjects=a.subjects,inputs=len(inputs))));return
    a.out.mkdir(parents=True,exist_ok=False);manifest=a.out/'manifest.json'
    record=dict(status='running',analysis=ANALYSIS,arguments={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items()},
        inputs=inputs,code_sha256=code_hashes(),python=sys.version,signals=SIGNALS,common_controls=CONTROL_NAMES,
        packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','nilearn','nibabel']},
        response='Run-wise percent signal change using retained-scan mean; fixed common DCT high-pass; no response-SD normalization',
        inference='Participant log(model SSE / task-baseline SSE), Holm across all pairs, epochs and schemes',
        primary_display=('Joint Goal/Action/Outcome prediction' if a.epochs==['joint'] else 'Outcome highlighted; all epochs reported')+'; all requested schemes reported. Follow-up analysis, not an independent confirmatory replication.',
        regularization='Nested leave-one-training-run-out selection of lambda; ridge alpha=n_train*lambda; identical candidate grids',
        interpretation='Conditional neural prediction using fixed behavioral fits; task-only common controls, plus '+('three separately weighted epoch signals from one candidate, fitted jointly' if a.epochs==['joint'] else 'one candidate signal at one epoch'))
    manifest.write_text(json.dumps(record,indent=2)+'\n')
    try:
        all_scores=[];all_runs=[];all_qc=[];all_coefs=[];all_tuning=[]
        predictions=a.out/'predictions';predictions.mkdir()
        for sid in a.subjects:
            print(f'Subject {sid}: PSC, common task designs and nested encoding CV',flush=True)
            runs,qc=prepare_subject(a,sid)
            scores,run_scores,coefs,tuning=score_subject(runs,sid,a.epochs,a.schemes,a.lambdas,predictions)
            all_scores.append(scores);all_runs.append(run_scores);all_qc.append(qc);all_coefs.append(coefs);all_tuning.append(tuning)
        arrays=[pd.concat(x,ignore_index=True) for x in [all_scores,all_runs,all_qc,all_coefs,all_tuning]]
        if a.subject_only:
            for name,frame in zip(OUTPUT_FILES,arrays):frame.to_csv(a.out/f'{name}.csv',index=False)
        else:write_group_outputs(*arrays,a.subjects,a.out)
        record.update(status='complete',output_sha256={name:common.digest(a.out/f'{name}.csv') for name in OUTPUT_FILES})
        print(f'Complete: {a.out}',flush=True)
    except BaseException as exc:
        record.update(status='failed',error=str(exc));raise
    finally:manifest.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
