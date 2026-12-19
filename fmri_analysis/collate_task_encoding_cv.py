#!/usr/bin/env python3
# Table 1 group collation: validate participant outputs and configuration consistency before
# combining results. Run after the participant jobs have completed.
"""Strict cohort collation for PSC common-task nested encoding comparisons."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import compare_task_encoding_cv as encoding


# Validate per-participant result files before accepting them into a group comparison.
def collect(root,subjects):
    buckets={name:[] for name in encoding.OUTPUT_FILES};sources=[];reference=None
    for sid in subjects:
        folder=root/f'sub-{sid:03d}';manifest=folder/'manifest.json'
        if not manifest.is_file():raise ValueError(f'Missing subject {sid}')
        m=json.loads(manifest.read_text());a=m['arguments']
        if m.get('status')!='complete' or m.get('analysis')!=encoding.ANALYSIS:raise ValueError('Incomplete/wrong analysis')
        if a['subjects']!=[sid] or not a['subject_only']:raise ValueError('Expected one-subject worker')
        if m['code_sha256']!=encoding.code_hashes():raise ValueError('Worker code differs from current code')
        if m['common_controls']!=encoding.CONTROL_NAMES or m['signals']!={k:list(v) for k,v in encoding.SIGNALS.items()}:raise ValueError('Design specification mismatch')
        signature=dict(arguments={k:v for k,v in a.items() if k not in ['subjects','out','subject_only','preflight']},
            code_sha256=m['code_sha256'],packages=m['packages'],signals=m['signals'],common_controls=m['common_controls'],
            model_code=sorted((r['path'],r['sha256']) for r in m['inputs'] if r['kind']=='model_code'))
        if reference is not None and signature!=reference:raise ValueError('Worker settings/code/packages differ')
        reference=signature;frames={}
        for name in encoding.OUTPUT_FILES:
            path=folder/f'{name}.csv'
            if not path.is_file() or m['output_sha256'].get(name)!=encoding.common.digest(path):raise ValueError(f'Missing/changed output: {sid}/{name}')
            frames[name]=pd.read_csv(path)
            if set(frames[name].subject_id)!={sid}:raise ValueError('Output subject mismatch')
        f=frames['fold_scores'];r=frames['run_scores'];q=frames['run_scaling_qc'];t=frames['inner_cv_scores'];c=frames['coefficients']
        dummy=[dict(run=i,session=encoding.session_for_run(i)) for i in range(1,7)]
        splits={(s,k):([x['run'] for x in tr],[x['run'] for x in te]) for s,k,tr,te in encoding.outer_folds(dummy,a['schemes'])}
        models=['baseline']+list(encoding.SIGNALS)
        keys=['subject_id','scheme','epoch','fold_id','model']
        expected={(sid,s,e,k,model) for s,k in splits for e in a['epochs'] for model in models}
        if f.duplicated(keys).any() or set(f[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Missing/duplicate fold/model rows')
        numeric=f[['sse','mse','baseline_sse','log_mse_ratio','n_test','n_train','selected_lambda','effective_alpha','design_columns']]
        if not np.isfinite(numeric.to_numpy()).all() or (f.sse<=0).any() or (f.baseline_sse<=0).any():raise ValueError('Invalid scores')
        if q.run.duplicated().any() or set(q.run)!=set(range(1,7)) or not (q.raw_mean>0).all():raise ValueError('Invalid scaling QC')
        for row in q.itertuples():
            if row.session!=encoding.session_for_run(row.run) or not 0<row.n_retained<=row.n_original:raise ValueError('Invalid run/session QC')
        counts=q.set_index('run').n_retained
        for row in f.itertuples():
            train,test=splits[row.scheme,row.fold_id]
            if json.loads(row.train_runs)!=train or json.loads(row.test_runs)!=test:raise ValueError('Invalid train/test split')
            if row.n_train!=counts.loc[train].sum() or row.n_test!=counts.loc[test].sum():raise ValueError('Scan count mismatch')
        for actual,wanted in [(f.mse,f.sse/f.n_test),(f.log_mse_ratio,np.log(f.sse/f.baseline_sse)),(f.effective_alpha,f.n_train*f.selected_lambda)]:
            if not np.allclose(actual,wanted,rtol=1e-8,atol=1e-10):raise ValueError('Score formula mismatch')
        for _,g in f.groupby(['scheme','epoch','fold_id']):
            b=g[g.model=='baseline'].iloc[0]
            if g.response_sha256.nunique()!=1 or not g.response_sha256.str.fullmatch('[0-9a-f]{64}').all():raise ValueError('Response fingerprints differ')
            if not np.allclose(g.baseline_sse,b.sse):raise ValueError('Baseline mismatch')

        for _,g in f[f.model=='baseline'].groupby(['scheme','fold_id']):
            if not np.allclose(g.sse,g.sse.iloc[0]) or g.selected_lambda.nunique()!=1:raise ValueError('Baseline differs across epochs')
        expected_runs={(sid,s,e,k,model,run) for s,k in splits for e in a['epochs'] for model in models for run in splits[s,k][1]}
        if r.duplicated(keys+['test_run']).any() or set(r[keys+['test_run']].itertuples(index=False,name=None))!=expected_runs:raise ValueError('Missing/duplicate test-run scores')
        if not np.isfinite(r[['sse','baseline_sse','n_test']].to_numpy()).all() or (r.sse<0).any():raise ValueError('Invalid run scores')
        for row in r.itertuples():
            if row.test_session!=encoding.session_for_run(row.test_run) or row.n_test!=counts.loc[row.test_run]:raise ValueError('Invalid test-run session/count')
        pooled=r.groupby(keys)[['sse','baseline_sse','n_test']].sum().sort_index()
        np.testing.assert_allclose(pooled,f.set_index(keys)[pooled.columns].sort_index(),rtol=1e-9,atol=1e-8)
        expected_tuning={(*k,lam) for k in expected for lam in a['lambdas']}
        if t.duplicated(keys+['penalty_lambda']).any() or set(t[keys+['penalty_lambda']].itertuples(index=False,name=None))!=expected_tuning:raise ValueError('Incomplete nested-CV grid')
        if not np.isfinite(t.inner_mse).all() or (t.inner_mse<0).any():raise ValueError('Invalid inner scores')
        selected=f.set_index(keys).selected_lambda
        for key,g in t.groupby(keys):
            winner=g.sort_values('penalty_lambda');loss=winner.inner_mse.to_numpy()
            want=winner.iloc[np.flatnonzero(np.isclose(loss,loss.min(),rtol=1e-10,atol=1e-12))[-1]].penalty_lambda
            if selected.loc[key]!=want or g.selected.sum()!=1 or g.loc[g.selected,'penalty_lambda'].iloc[0]!=want:raise ValueError('Invalid inner-CV selection')
        if c.duplicated(keys+['column']).any() or not set(c.column)<=set(encoding.CONTROL_NAMES+(['target_'+e for e in encoding.common.EPOCHS] if a['epochs']==['joint'] else ['target'])):raise ValueError('Invalid coefficient columns')
        if not np.isfinite(c[['coefficient_standardized','coefficient_design_units','training_design_mean','training_design_sd','intercept']].to_numpy()).all():raise ValueError('Invalid coefficients')
        sizes=c.groupby(keys).size().reindex(f.set_index(keys).index,fill_value=0)
        if not np.array_equal(sizes.to_numpy(),f.design_columns.to_numpy()):raise ValueError('Coefficient count mismatch')
        for name,frame in frames.items():buckets[name].append(frame)
        sources.append(dict(subject_id=sid,manifest=str(manifest.resolve()),manifest_sha256=encoding.common.digest(manifest),output_sha256=m['output_sha256']))
    return [pd.concat(buckets[name],ignore_index=True) for name in encoding.OUTPUT_FILES],reference,sources


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path)
    p.add_argument('--subjects',nargs='+',type=int,default=encoding.common.SUBJECTS);a=p.parse_args()
    if len(a.subjects)<2 or len(a.subjects)!=len(set(a.subjects)) or set(a.subjects)-set(encoding.common.SUBJECTS):p.error('Need at least two unique eligible subjects')
    frames,settings,sources=collect(a.root,a.subjects)
    out=a.out or a.root/'group';out.mkdir(parents=True,exist_ok=False)
    record=dict(status='running',analysis=encoding.ANALYSIS,subjects=a.subjects,shared_settings=settings,sources=sources,
        collator_sha256=encoding.common.digest(__file__),inference='Equal-participant log MSE ratios; Holm across all model pairs, epochs and schemes')
    try:encoding.write_group_outputs(*frames,a.subjects,out);record['status']='complete';print(f'Collated {len(a.subjects)} subjects: {out}')
    except BaseException as exc:record.update(status='failed',error=str(exc));raise
    finally:(out/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
