#!/usr/bin/env python3
# Shared encoding-analysis preparation: replay candidate models on common recorded trials,
# construct common controls, and evaluate held-out runs. Table 1 imports these preparation
# helpers.
"""All-subject common-control neural comparison; see compare_common_controls_loro.md.

Generates target designs from recorded behavior and existing fitted parameters.
One entry point runs model replay, design construction, and neural cross-validation.
"""
import argparse
import contextlib
from datetime import datetime
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import pickle
import sys


for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import numpy as np
import pandas as pd
from scipy import stats

SUBJECTS = sorted(set(range(10, 43)) - {22, 23, 27, 40})
MODELS = ['momentum_learn_alt_goal', 'momentum', 'momentum_with_pros_subgoal',
          'momentum_with_pers_subgoal', 'prospective', 'td_persistence',
          'retrospective', 'progress']
PREFIX = 'composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_progress'
SERVER_PROJECT = Path('/home/saenugu/Projects/goal-switching-fmri')
# Use the released behavior by default; retain the server fallback for older checkouts.
BUNDLED_BEHAVIOR_ROOT = Path(__file__).resolve().parents[1] / 'data/behavioral'
DEFAULT_BEHAVIOR_ROOT = Path(os.environ.get('GOAL_SWITCHING_BEHAVIOR_ROOT', str(
    BUNDLED_BEHAVIOR_ROOT if BUNDLED_BEHAVIOR_ROOT.is_dir() else SERVER_PROJECT/'fmri/subject_data'
)))

SERVER_DERIVATIVES = Path('/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives')
EPOCHS = ['goal', 'action', 'outcome']
MOTION = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paths(args, sid, run):
    subject = f'sub-GoalSwitching{sid:03d}'
    stem = f'{subject}_ses-1_task-gs_run-{run}'
    func = args.derivatives / subject / 'ses-1/func'
    folders = list(args.behavior_root.glob(f'scan_{sid:03d}_*'))
    if len(folders) != 1:
        raise ValueError(f'Subject {sid}: expected one behavior folder, found {len(folders)}')
    return dict(bold=func/f'{stem}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz',
                confounds=func/f'{stem}_desc-confounds_timeseries.tsv',
                behavior=folders[0]/f'sub-{sid}_run-{run}_data.pkl',
                designs={m: args.design_root/f'{args.event_prefix}_{m}'/subject/
                         f'{stem}_design_matrix.csv' for m in args.models} if args.design_root is not None else {})


def inventory(args):
    records = []
    missing = []
    for sid in args.subjects:

        replay_inputs = []
        if args.design_root is None:
            for run in range(1,7):
                replay_inputs.append(('replay_behavior',paths(args,sid,run)['behavior']))
            folder = paths(args,sid,1)['behavior'].parent
            replay_inputs += [('task_design',folder/f'main_task_session_{session}.json') for session in (1,2)]
            replay_inputs += [('fit:'+m,args.model_results/f'{m}_0/{sid}.pkl') for m in args.models]
        for kind,path in replay_inputs:
            if not path.is_file(): missing.append(str(path)); continue
            records.append(dict(subject=sid,kind=kind,path=str(path.resolve()),sha256=digest(path)))
        for run in args.runs:
            p = paths(args, sid, run)
            for kind, path in [(k,p[k]) for k in ('bold','confounds','behavior')] + [
                    ('design:'+m, f) for m,f in p['designs'].items()]:
                if not path.is_file():
                    missing.append(str(path)); continue
                st = path.stat()
                rec = dict(subject=sid, run=run, kind=kind, path=str(path.resolve()),
                           size=st.st_size, mtime_ns=st.st_mtime_ns)
                if kind != 'bold':
                    rec['sha256'] = digest(path)
                records.append(rec)
    if args.design_root is None:
        for name in ['create_model_parameter_df.py','datautils.py','run_model.py','missing_data_handler.py','models/model.py']:
            if not (args.model_code_root/name).is_file(): missing.append(str(args.model_code_root/name))
        for path in args.model_code_root.rglob('*.py'):
            records.append(dict(kind='model_code',path=str(path.resolve()),sha256=digest(path)))
    if missing:
        raise FileNotFoundError('Required inputs missing (no subjects/runs silently skipped):\n'+'\n'.join(missing))
    return records


def task_events(data):
    """Common controls from recorded behavior only; gap intervals are explicit nuisances.

    Goal/action durations equal observed RT; outcome duration follows existing code
    (2.25 s). Missing internal trial IDs are not silently called measured completions.
    Their entire inter-trial gap gets a separate nuisance event.
    """
    start = float(data['run_start_time'])
    rows = []
    prev = None
    gaps = 0
    def add(name, onset, duration, amplitude=1., extended=False):
        if onset is None or not np.isfinite(onset):
            return
        if duration is None or not np.isfinite(duration) or duration < 0:
            raise ValueError(f'Invalid duration for {name}: {duration}')
        rows.append((name, float(onset)-start, float(duration), float(amplitude), extended))
    for block_id in sorted(data['GoalSwitching'], key=int):
        block = data['GoalSwitching'][block_id]
        keys = sorted((int(k.split('_')[1]) for k in block if k.startswith('trial_')))
        last_number = None
        for number in keys:
            t = block[f'trial_{number}']
            expected = 0 if last_number is None else last_number+1
            if number > expected:
                a = prev.get('trial_end_time') if prev is not None else start
                b = t.get('trial_start_time')
                if a is None or b is None or b <= a:
                    raise ValueError('Cannot time missing-trial interval')
                add('unrecorded_trial_interval', a, b-a); gaps += number-expected
                prev = None
            goal = t.get('goal_selected'); resource = t.get('resource_selected')
            go = t.get('goal_onset_time'); ac = t.get('action_onset_time'); ou = t.get('outcome_onset_time')
            grt = t.get('probe_rt', t.get('goal_rt'))
            if go is not None and grt is None:
                end = t.get('goal_probe_end_time')
                grt = end-go if end is not None else None
            art = t.get('action_rt')
            if ac is not None and art is None:
                end = t.get('action_end_time')
                art = end-ac if end is not None else None
            if not t.get('goal_completion',False):
                add('epoch_goal',go,grt); add('epoch_action',ac,art); add('epoch_outcome',ou,2.25)

                if goal != 'SH': add('goal_'+str(goal),go,grt)
                button = t.get('action_keypress')
                if isinstance(button,list): button = button[0] if button else None


                if resource is None and button is None:
                    add('action_identity_missing',ac,art)
                else:
                    if resource != 'G': add('resource_'+str(resource),ac,art)
                    if str(button) != '1': add('button_'+str(button),ac,art)
                if prev is not None and goal in ('SH','BR','HO') and prev.get('goal_selected') in ('SH','BR','HO'):
                    if goal != prev['goal_selected']: add('goal_switch',go,grt,extended=True)
                    elif resource in ('G','M','S','C') and prev.get('resource_selected') in ('G','M','S','C') and resource != prev['resource_selected']:
                        add('subgoal_switch_given_goal_stay',ac,art,extended=True)
                if t.get('action_outcome') == 1: add('resource_success',ou,2.25,extended=True)
            else:
                add('recorded_completion',go,0.)
            prev = t; last_number = number
    return rows, gaps


PROGRESS_CONTROLS = ['chosen_goal_progress','chosen_subgoal_progress',
    'alt_goal_progress','alt_subgoal_progress','goal_switch','subgoal_switch']


def progress_switch_events(data):
    """Six observed controls at all epochs, independent of candidate models.

    Progress is pre-action fraction completed. Alternatives are maxima over
    unchosen goals and unfinished unchosen subgoals of the chosen goal.
    No available alternative subgoal is coded zero. Switches are 0/1 observed
    changes; unknown transitions contribute no switch event.
    """
    rows=[]; prev=None; start=float(data['run_start_time'])
    for block_id in sorted(data['GoalSwitching'],key=int):
        block=data['GoalSwitching'][block_id]; last=None; prev=None
        for number in sorted(int(k.split('_')[1]) for k in block if k.startswith('trial_')):
            t=block[f'trial_{number}']
            if number != (0 if last is None else last+1): prev=None
            last=number
            goal=t.get('goal_selected'); resource=t.get('resource_selected')
            if target_exclusion(t) is not None:
                prev=None
                continue
            progress=t['goal_progress_pre']
            gp={g:sum(v[0] for v in sub.values())/sum(v[1] for v in sub.values()) for g,sub in progress.items()}
            alternatives=[v for g,v in gp.items() if g!=goal]
            if not alternatives: raise ValueError('No alternative goal in recorded progress')
            sub=progress[goal]
            alternatives_sub=[v[0]/v[1] for r,v in sub.items() if r!=resource and v[0]<v[1]]
            values=dict(chosen_goal_progress=gp[goal],chosen_subgoal_progress=sub[resource][0]/sub[resource][1],
                alt_goal_progress=max(alternatives),alt_subgoal_progress=max(alternatives_sub,default=0.),
                goal_switch=float(prev is not None and goal!=prev[0]),
                subgoal_switch=float(prev is not None and resource!=prev[1]))
            for epoch in EPOCHS:
                onset=t.get(epoch+'_onset_time')
                if onset is None: continue
                duration=2.25 if epoch=='outcome' else t.get('probe_rt' if epoch=='goal' else 'action_rt')
                if duration is None:
                    end=t.get('goal_probe_end_time' if epoch=='goal' else 'action_end_time')
                    duration=end-onset if end is not None else None
                if duration is None or not np.isfinite(duration) or duration<0: raise ValueError('Invalid control duration')
                for name,value in values.items():
                    if not np.isfinite(value): raise ValueError('Nonfinite progress/switch control')
                    rows.append((name+'_at_'+epoch,float(onset)-start,float(duration),value,False))
            prev=(goal,resource)
    return rows


def independent_controls(train, test, names):
    """Remove exact linear dependencies using training predictors only."""
    sd=train.std(0); active=np.flatnonzero(sd>1e-10)
    z=(train[:,active]-train[:,active].mean(0))/sd[active]
    keep=[]
    for j in range(z.shape[1]):
        residual=z[:,j]-z[:,keep]@np.linalg.lstsq(z[:,keep],z[:,j],rcond=None)[0]
        if np.linalg.norm(residual)>1e-10*np.linalg.norm(z[:,j]): keep.append(j)
    selected=active[keep]
    return train[:,selected],test[:,selected],[names[i] for i in range(len(names)) if i not in selected]


def target_in_control_span(controls,target):
    sd=controls.std(0); active=sd>1e-10
    x=(controls[:,active]-controls[:,active].mean(0))/sd[active]
    y=target-target.mean()
    residual=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    return bool(np.linalg.norm(residual)<=1e-10*max(np.linalg.norm(y),1.))


def convolve_events(rows, n, tr):
    from nilearn.glm.first_level import compute_regressor
    times = np.arange(n)*tr
    columns = {}
    extended = set()
    for name in sorted({r[0] for r in rows}):
        selected = [r for r in rows if r[0] == name]
        condition = np.array([[r[1],r[2],r[3]] for r in selected]).T
        if np.any(condition[0] < -24) or np.any(condition[0] >= n*tr):
            raise ValueError(f'Event outside acquisition: {name}')
        x,_ = compute_regressor(condition, 'spm', times, con_id=name)
        columns[name] = x[:,0]
        if selected[0][4]: extended.add(name)
    return columns, extended


# Construct nuisance inputs separately from model-derived task signals.
def confound_data(frame, fd_threshold, include_regressors=True):
    names = [m+s for m in MOTION for s in ('','_derivative1','_power2','_derivative1_power2')] + ['white_matter','csf']
    if not include_regressors: names=[]
    missing = set(names+['framewise_displacement'])-set(frame.columns)
    if missing: raise ValueError('Missing fMRIPrep confounds: '+str(sorted(missing)))
    values = frame[names].to_numpy(float)

    for j,name in enumerate(names):
        if '_derivative1' in name and np.isnan(values[0,j]): values[0,j] = 0.
    if not np.isfinite(values).all(): raise ValueError('Nonfinite confounds beyond allowed first derivatives')
    fd = frame.framewise_displacement.to_numpy(float).copy()
    if np.isnan(fd[0]): fd[0] = 0.
    if not np.isfinite(fd).all(): raise ValueError('Nonfinite framewise displacement')
    keep = fd <= fd_threshold
    for name in frame:
        if name.startswith('non_steady_state_outlier'):
            keep &= frame[name].to_numpy() == 0
    return dict(zip(names,values.T)), keep


def filter_fixed(values, keep, tr, high_pass):
    """Known-time DCT projection, identical for all columns and models.

    Projection is formed on retained volumes; censored values cannot contaminate it.
    No candidate signals or response-driven selection enter this operator.
    """
    n = len(values)
    order = int(np.floor(2*n*tr*high_pass))
    t = np.arange(n)+.5
    basis = np.column_stack([np.ones(n)]+[np.cos(np.pi*k*t/n) for k in range(1,order+1)])
    b = basis[keep]
    if len(b) <= b.shape[1]+5: raise ValueError('Too few retained volumes for drift projection')
    v = np.asarray(values)[keep]
    return v-b@np.linalg.lstsq(b,v,rcond=None)[0]


def extract_signal(path, center, radius, reference=None):
    import nibabel as nib
    img = nib.load(path, keep_file_open=True)
    if len(img.shape) != 4: raise ValueError(f'Expected 4D BOLD: {path}')
    if reference is not None and (img.shape[:3] != reference[0] or not np.allclose(img.affine,reference[1])):
        raise ValueError('BOLD spatial grids differ across runs; resample consistently first')
    coords = np.indices(img.shape[:3]).reshape(3,-1).T
    xyz = nib.affines.apply_affine(img.affine,coords)
    mask = np.linalg.norm(xyz-np.asarray(center),axis=1) <= radius
    if not mask.any(): raise ValueError('ROI contains no voxels')

    signal = np.array([np.asarray(img.dataobj[...,i]).reshape(-1)[mask].mean() for i in range(img.shape[3])])
    if not np.isfinite(signal).all(): raise ValueError('Nonfinite ROI signal')
    return signal, int(mask.sum()), (img.shape[:3],img.affine), float(img.header.get_zooms()[3])


def replay_models(args, sid):
    """Reuse the established model equations and completion-state reconstruction.

    Do this once across ALL six runs, not separately at each CV fold/run. Existing
    behavioral fits are fixed inputs; no held-out neural response is used here.
    """
    os.environ['GOAL_SWITCHING_BEHAVIOR_ROOT'] = str(args.behavior_root.resolve())
    os.environ['GOAL_SWITCHING_MODEL_RESULTS'] = str(args.model_results.resolve())
    sys.path.insert(0,str(args.model_code_root.resolve()))
    destination = args.out/'model_trials'
    destination.mkdir(exist_ok=True)
    with (destination/f'sub-{sid}_replay.log').open('w') as log, contextlib.redirect_stdout(log):
        import datautils
        if Path(datautils.FMRI_SUB_BEHAVIOR).resolve() != args.behavior_root.resolve() or Path(datautils.MODEL_RESULTS).resolve() != args.model_results.resolve():
            raise RuntimeError('Model loader path mismatch: deploy updated analysis/src/datautils.py with the runner')
        from create_model_parameter_df import ModelParameterDF
        frames = {}
        for model in args.models:
            np.random.seed(args.seed+sid)
            frame = ModelParameterDF(sid,model,data_type='fmri').create_df()
            if frame.duplicated(['block_num','trial_num']).any():
                raise ValueError(f'Duplicate model trial keys: {sid}/{model}')
            frame.to_csv(destination/f'sub-{sid}_{model}.csv',index=False)
            frames[model] = frame
    return frames


def target_exclusion(trial):
    """Observed-data eligibility matching Model.run_subject_action_trial."""
    if trial.get('goal_completion',False): return 'recorded_completion'
    goal = trial.get('goal_selected'); resource = trial.get('resource_selected')
    if goal not in ('SH','BR','HO') or trial.get('action_selected') is None:
        return 'missing_choice'
    progress = trial['goal_progress_pre']
    selected = progress[goal]
    if resource not in selected or selected[resource][0]>=selected[resource][1]:
        return 'incongruent_or_finished_subgoal'
    if any(sum(v[0] for v in g.values())/sum(v[1] for v in g.values())>.99 for g in progress.values()):
        return 'completed_goal_present'
    return None


def generate_targets(args, sid, run, data, frames, n_scans):
    """Convolve values on the same recorded event support for every candidate.

    Reconstructed trials affect state replay, but are not treated as measured
    target events. Missing observed choices are excluded from target events.
    """
    from nilearn.glm.first_level import compute_regressor
    targets = {}; reference_support = {}; report = []
    root = args.out/'generated_designs'/f'sub-{sid:03d}'
    root.mkdir(parents=True,exist_ok=True)
    start = float(data['run_start_time'])
    times = np.arange(n_scans)*args.tr
    for model,frame in frames.items():
        run_frame = frame.loc[frame.run_num==run].copy()
        run_frame['local_block'] = run_frame.block_num.astype(int)%6
        indexed = run_frame.set_index(['local_block','trial_num'])
        design = {}
        for epoch in args.epochs:
            column = f'chosen_goal_value_at_{epoch}_onset_time'
            if column not in frame: raise ValueError(f'Missing model value {model}/{column}')
            events = []; support = []; excluded = {}
            for block_id in sorted(data['GoalSwitching'],key=int):
                block = data['GoalSwitching'][block_id]
                for number in sorted(int(k.split('_')[1]) for k in block if k.startswith('trial_')):
                    trial = block[f'trial_{number}']
                    reason = target_exclusion(trial)
                    if reason is not None:
                        excluded[reason] = excluded.get(reason,0)+1
                        continue
                    onset = trial.get(epoch+'_onset_time')
                    if onset is None: continue
                    key = (int(block_id)%6,number)
                    if key not in indexed.index: raise ValueError(f'Missing replayed trial {sid}/{model}/{run}/{key}')
                    value = float(indexed.loc[key,column])
                    if not np.isfinite(value):
                        raise ValueError(f'Nonfinite value on recorded chosen-goal event: {sid}/{model}/{run}/{key}/{epoch}')
                    if epoch == 'outcome': duration = 2.25
                    else:
                        rt = 'probe_rt' if epoch=='goal' else 'action_rt'
                        end = 'goal_probe_end_time' if epoch=='goal' else 'action_end_time'
                        duration = trial.get(rt)
                        if duration is None and trial.get(end) is not None: duration = trial[end]-onset
                    if duration is None or not np.isfinite(duration) or duration<0:
                        raise ValueError(f'Invalid target duration: {sid}/{run}/{key}/{epoch}')
                    relative = float(onset)-start
                    if not -24<=relative<n_scans*args.tr: raise ValueError('Target event outside acquisition')
                    events.append((relative,float(duration),value))
                    support.append((key,relative,float(duration)))
            if not events: raise ValueError(f'No target events: {sid}/{run}/{model}/{epoch}')
            if epoch in reference_support and support!=reference_support[epoch]:
                raise ValueError('Candidate models have different event support')
            reference_support[epoch] = support
            x,_ = compute_regressor(np.asarray(events).T,'spm',times,con_id=column)
            targets[model,epoch] = x[:,0]; design[column] = x[:,0]
            pd.DataFrame(events,columns=['onset','duration','modulation']).to_csv(root/f'run-{run}_{model}_{epoch}_events.csv',index=False)
            report.append(dict(model=model,epoch=epoch,n_events=len(events),exclusions=excluded))
        pd.DataFrame(design,index=pd.Index(times,name='time')).to_csv(root/f'run-{run}_{model}_design.csv')
    (root/f'run-{run}_target_qc.json').write_text(json.dumps(report,indent=2)+'\n')
    return targets


def prepare_subject(args, sid):
    raw = []
    reference = None
    frames = replay_models(args,sid) if args.design_root is None else None
    for run in args.runs:
        p = paths(args,sid,run)
        y,nvox,reference,tr = extract_signal(p['bold'],args.roi_center,args.roi_radius,reference)
        if not np.isclose(tr,args.tr,atol=1e-4): raise ValueError(f'TR mismatch: {tr} vs {args.tr}')
        frame = pd.read_csv(p['confounds'],sep='\t')
        if len(frame) != len(y): raise ValueError('Confounds/BOLD length mismatch')
        common,keep = confound_data(frame,args.fd_threshold,include_regressors=args.specifications!=['progress_switch'])
        if keep.sum() < args.min_scans: raise ValueError(f'Subject {sid} run {run}: fewer than {args.min_scans} retained scans')
        with p['behavior'].open('rb') as f: data = pickle.load(f)
        if args.specifications == ['progress_switch']:
            events=progress_switch_events(data)
            gaps=0
            for block in data['GoalSwitching'].values():
                ids=sorted(int(k.split('_')[1]) for k in block if k.startswith('trial_'))
                gaps+=sum(b-a-1 for a,b in zip([-1]+ids,ids))
            common={}
        else:
            events,gaps = task_events(data)
        task,extended = convolve_events(events,len(y),args.tr)
        common.update(task)
        if args.specifications == ['progress_switch']:
            for name in PROGRESS_CONTROLS:
                for epoch in EPOCHS: common.setdefault(name+'_at_'+epoch,np.zeros(len(y)))
        targets = generate_targets(args,sid,run,data,frames,len(y)) if frames is not None else {}
        for model,path in p['designs'].items():
            dm = pd.read_csv(path,index_col=0)
            if len(dm) != len(y) or not np.allclose(dm.index.to_numpy(float),np.arange(len(y))*args.tr,atol=1e-3):
                raise ValueError(f'Design time grid/BOLD mismatch: {path}')
            for epoch in args.epochs:
                column = f'chosen_goal_value_at_{epoch}_onset_time'
                if column not in dm: raise ValueError(f'Missing {column}: {path}')
                targets[model,epoch] = dm[column].to_numpy(float)
        raw.append(dict(run=run,y=y,common=common,extended=extended,targets=targets,
                        keep=keep,n_voxels=nvox,unrecorded_trials=gaps))

    names = sorted(set().union(*(set(r['common']) for r in raw)))
    extended = set().union(*(r['extended'] for r in raw))
    prepared = []
    for r in raw:
        keys = list(r['targets'])
        matrix = np.column_stack([r['y']]+[r['common'].get(k,np.zeros(len(r['y']))) for k in names]+[r['targets'][k] for k in keys])
        if not np.isfinite(matrix).all(): raise ValueError('Nonfinite response/design')
        filtered = filter_fixed(matrix,r['keep'],args.tr,args.high_pass)
        design_dir = args.out/'common_designs'/f'sub-{sid:03d}'
        design_dir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(matrix[:,1:1+len(names)],columns=names,index=np.arange(len(matrix))*args.tr).to_csv(design_dir/f'run-{r["run"]}_controls.csv')
        pd.DataFrame(filtered,columns=['response']+names+[f'{m}:{e}' for m,e in keys],index=np.flatnonzero(r['keep'])).to_csv(design_dir/f'run-{r["run"]}_filtered.csv')
        prepared.append(dict(run=r['run'],y=filtered[:,0],
            raw_y=matrix[r['keep'],0],raw_common=matrix[r['keep'],1:1+len(names)],
            raw_targets=dict(zip(keys,matrix[r['keep'],1+len(names):].T)),
            common=filtered[:,1:1+len(names)],names=names,extended=extended,
            targets=dict(zip(keys,filtered[:,1+len(names):].T)),
            scans=np.flatnonzero(r['keep']),n_original=len(r['y']),n_voxels=r['n_voxels'],
            unrecorded_trials=r['unrecorded_trials']))
    return prepared


# Estimate standardization and encoding coefficients on training rows before predicting test
# rows.
def predict_fold(train_x, train_y, test_x, alpha):
    """Training-only standardization and fixed ridge; intercept not penalized."""
    mean = train_x.mean(axis=0); sd = train_x.std(axis=0)
    active = sd > 1e-10
    x = (train_x[:,active]-mean[active])/sd[active]
    z = (test_x[:,active]-mean[active])/sd[active]
    ym = train_y.mean()

    coef = np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(train_y-ym))
    pred = ym+z@coef
    return pred,dict(rank=int(np.linalg.matrix_rank(x)) if x.shape[1] else 0,columns=int(x.shape[1]),
                     condition=float(np.linalg.cond(x)) if x.shape[1] else 0.,
                     dropped_constant_columns=int((~active).sum()))


def score_subject(runs, models, epochs, specifications, alpha, sid, output=None):
    records = []
    for specification,epoch in itertools.product(specifications,epochs):
        select = [i for i,k in enumerate(runs[0]['names']) if specification == 'extended' or k not in runs[0]['extended']]
        for held in runs:
            training = [r for r in runs if r['run'] != held['run']]
            yt = np.concatenate([r['y'] for r in training]); yv = held['y']
            ct = np.vstack([r['common'][:,select] for r in training]); cv = held['common'][:,select]
            dropped=[]
            if specification=='progress_switch':
                ct,cv,dropped=independent_controls(ct,cv,[runs[0]['names'][i] for i in select])
            predictions = dict(scan=held['scans'],observed=yv)
            base_sse = None
            for model in ['baseline']+models:
                xt,xv = ct,cv
                redundant=False
                if model != 'baseline':
                    target = np.concatenate([r['targets'][model,epoch] for r in training])
                    if target.std() < 1e-10: raise ValueError(f'Constant training target: {sid}, {held["run"]}, {model}, {epoch}')
                    redundant=specification=='progress_switch' and target_in_control_span(ct,target)
                    if not redundant:
                        xt = np.column_stack([ct,target]); xv = np.column_stack([cv,held['targets'][model,epoch]])
                predicted,diagnostics = predict_fold(xt,yt,xv,alpha)
                diagnostics.update(target_redundant_with_controls=redundant,dropped_common_columns=json.dumps(dropped))
                sse = float(np.sum((yv-predicted)**2))
                if model == 'baseline':
                    base_sse = sse
                    if base_sse <= 1e-20: raise ValueError('Degenerate baseline prediction error')
                records.append(dict(subject_id=sid,specification=specification,epoch=epoch,
                    model=model,heldout_run=held['run'],n_test=len(yv),n_train=len(yt),
                    sse=sse,mse=sse/len(yv),baseline_sse=base_sse,
                    delta_mse=(base_sse-sse)/len(yv),skill=1-sse/base_sse,**diagnostics))
                predictions[model] = predicted
            if output is not None:
                pd.DataFrame(predictions).to_csv(output/f'sub-{sid}_{specification}_{epoch}_run-{held["run"]}.csv',index=False)
    return pd.DataFrame(records)


def holm(p):
    p = np.asarray(p,float); order = np.argsort(p)
    adjusted = np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    result = np.empty(len(p)); result[order] = adjusted
    return result


def summarize(folds, subjects):
    keys = ['subject_id','specification','epoch','model']
    participant = folds.groupby(keys,as_index=False).agg(sse=('sse','sum'),baseline_sse=('baseline_sse','sum'),n_scans=('n_test','sum'),n_runs=('heldout_run','nunique'))
    participant['mse'] = participant.sse/participant.n_scans
    participant['delta_mse'] = (participant.baseline_sse-participant.sse)/participant.n_scans
    participant['skill'] = 1-participant.sse/participant.baseline_sse
    summaries = []
    tests = []
    for (spec,epoch),group in participant.groupby(['specification','epoch']):
        wide = group.pivot(index='subject_id',columns='model',values='skill').reindex(subjects)
        if wide.isna().any().any(): raise ValueError('Incomplete paired subject/model cohort')
        for model in wide:
            values = wide[model].to_numpy(); sem = stats.sem(values) if len(values)>1 else np.nan
            half = stats.t.ppf(.975,len(values)-1)*sem
            summaries.append(dict(specification=spec,epoch=epoch,model=model,n_subjects=len(values),
                mean_skill=values.mean(),sem_skill=sem,ci_low=values.mean()-half,ci_high=values.mean()+half))
        for a,b in itertools.combinations(wide.columns,2):
            delta = (wide[a]-wide[b]).to_numpy()
            if len(delta)<2: stat,p = np.nan,np.nan
            elif np.all(np.abs(delta)<1e-12): stat,p = 0.,1.
            else: stat,p = stats.ttest_1samp(delta,0)
            tests.append(dict(specification=spec,epoch=epoch,model_a=a,model_b=b,
                n_subjects=len(delta),mean_skill_a_minus_b=delta.mean(),t=stat,p=p))
    tests = pd.DataFrame(tests)
    tests['p_holm_all_comparisons'] = np.nan
    valid = tests.p.notna()
    tests.loc[valid,'p_holm_all_comparisons'] = holm(tests.loc[valid,'p'])
    return participant,pd.DataFrame(summaries),tests


def write_group_outputs(folds, subjects, out):
    participant,group,tests = summarize(folds,subjects)
    for name,frame in [('fold_scores',folds),('participant_scores',participant),('group_summary',group),('paired_tests',tests)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for (spec,epoch),g in group[group.model!='baseline'].groupby(['specification','epoch']):
        g = g.sort_values('mean_skill');fig,ax = plt.subplots(figsize=(9,5))
        ax.barh(g.model,100*g.mean_skill,xerr=100*(g.ci_high-g.mean_skill),color='#007F86')
        ax.axvline(0,color='black',lw=.8);ax.set_xlabel('Held-out error reduction vs common controls (%)')
        ax.set_title(f'{spec} controls · {epoch} · n={len(subjects)}');fig.tight_layout()
        fig.savefig(out/f'comparison_{spec}_{epoch}.png',dpi=180);plt.close(fig)


def parse_args(default_output_prefix='common_controls_loro_29_'):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--derivatives',type=Path,default=SERVER_DERIVATIVES/'fmriprep-23p1p3')
    p.add_argument('--behavior-root',type=Path,default=DEFAULT_BEHAVIOR_ROOT)
    p.add_argument('--model-results',type=Path,default=SERVER_PROJECT/'analysis/results')
    p.add_argument('--model-code-root',type=Path,default=Path(__file__).resolve().parents[1]/'analysis/src')
    p.add_argument('--design-root',type=Path,help='Optional legacy input: reuse saved independent-run designs instead of generating them')
    p.add_argument('--out',type=Path,default=SERVER_DERIVATIVES/(default_output_prefix+datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--subjects',nargs='+',type=int,default=SUBJECTS)
    p.add_argument('--runs',nargs='+',type=int,default=list(range(1,7)))
    p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    p.add_argument('--epochs',nargs='+',choices=EPOCHS,default=EPOCHS)
    p.add_argument('--specifications',nargs='+',choices=['core','extended','progress_switch'],default=['progress_switch'])
    p.add_argument('--event-prefix',default=PREFIX)
    p.add_argument('--roi-center',nargs=3,type=float,default=[-2,40,-4])
    p.add_argument('--roi-radius',type=float,default=5.)
    p.add_argument('--tr',type=float,default=1.12)
    p.add_argument('--high-pass',type=float,default=1/128)
    p.add_argument('--fd-threshold',type=float,default=.5)
    p.add_argument('--min-scans',type=int,default=100)
    p.add_argument('--seed',type=int,default=20261216,help='Seed for fixed-parameter behavioral replay')
    p.add_argument('--alpha',type=float,default=1.,help='Fixed ridge penalty; never tuned on held-out BOLD')
    p.add_argument('--subject-only',action='store_true',help='One-subject worker: write fold scores; defer group inference to collator')
    p.add_argument('--preflight',action='store_true',help='Read-only input inventory; creates no outputs')
    a = p.parse_args()
    for name in ('subjects','runs','models','epochs','specifications'):
        if len(getattr(a,name)) != len(set(getattr(a,name))): p.error(f'Duplicate {name}')
    if set(a.subjects)-set(SUBJECTS): p.error('Subjects must be from the 29-person cohort; 22,23,27,40 are excluded')
    if len(a.runs)<2 or set(a.runs)-set(range(1,7)): p.error('Need at least two distinct runs from 1..6')
    if a.alpha<=0 or a.roi_radius<=0 or a.tr<=0 or not 0<=a.high_pass<.5/a.tr or a.fd_threshold<0 or a.min_scans<2:
        p.error('Invalid numeric setting')
    if a.subject_only and len(a.subjects)!=1: p.error('--subject-only requires exactly one subject')
    if 'progress_switch' in a.specifications and a.specifications!=['progress_switch']:
        p.error('Run progress_switch separately from legacy core/extended specifications')
    return a


def main():
    a = parse_args()
    records = inventory(a)
    if a.preflight:
        print(json.dumps(dict(subjects=a.subjects,runs=a.runs,inputs=len(records),status='inputs present'),indent=2));return
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'predictions').mkdir();(a.out/'subjects').mkdir()
    metadata = dict(status='running',arguments={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items()},
        script_sha256=digest(__file__),inputs=records,python=sys.version,
        design_source='generated from fixed behavioral fits' if a.design_root is None else 'saved design CSVs',
        target_events='Recorded valid chosen-goal events only; completion reconstruction used for model state, not measured event timings',
        packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','nilearn','nibabel']},
        interpretation='Conditional encoding of fixed behavioral model signals; not held-out behavioral prediction. Fixed run-wise DCT filtering; no test-response SD normalization. MSE, not independent-scan Gaussian likelihood.',
        multiplicity='Holm correction across all reported pairs, epochs and control specifications',
        control_definition='18 columns: six progress/switch controls at all epochs; pre-action progress; maximum unchosen goal and unfinished unchosen subgoal progress; absent alternative subgoal=0; switches=0/1; resource switch regardless of goal stay' if a.specifications==['progress_switch'] else 'legacy core/extended',
        bold_provenance='BOLD inputs recorded by path/size/mtime; other inputs SHA256 hashed')
    manifest = a.out/'manifest.json'
    manifest.write_text(json.dumps(metadata,indent=2)+'\n')
    all_folds = []
    try:
        for sid in a.subjects:
            print(f'Subject {sid}: preparing {len(a.runs)} runs',flush=True)
            runs = prepare_subject(a,sid)
            qc = [dict(run=r['run'],n_original=r['n_original'],n_retained=len(r['y']),n_voxels=r['n_voxels'],
                       unrecorded_trials=r['unrecorded_trials'],control_columns=r['names'],extended_columns=sorted(r['extended'])) for r in runs]
            (a.out/'subjects'/f'{sid}_qc.json').write_text(json.dumps(qc,indent=2)+'\n')
            folds = score_subject(runs,a.models,a.epochs,a.specifications,a.alpha,sid,a.out/'predictions')
            folds.to_csv(a.out/'subjects'/f'{sid}_folds.csv',index=False); all_folds.append(folds)
        folds = pd.concat(all_folds,ignore_index=True)
        if not a.subject_only:
            write_group_outputs(folds,a.subjects,a.out)
        else:
            folds.to_csv(a.out/'fold_scores.csv',index=False)
        metadata['fold_scores_sha256'] = digest(a.out/'fold_scores.csv')
        metadata['status'] = 'complete'
        print(f'Complete: {a.out.resolve()}',flush=True)
    except BaseException as exc:
        metadata.update(status='failed',error=str(exc));raise
    finally:
        manifest.write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    main()
