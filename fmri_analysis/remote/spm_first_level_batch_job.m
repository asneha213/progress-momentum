% SPM participant evidence pipeline: load fMRIPrep images and event TSVs, smooth images, fit a
% Bayesian GLM, and save evidence for group BMS.


function spm_first_level_batch_job(subject_id, event_name, cond_name, mask_name)
addpath('/home/saenugu/Downloads/spm/spm');
spm('defaults', 'FMRI');
spm_jobman('initcfg');


spm('CmdLine', 1);
spm_get_defaults('cmdline', true);



subject_label = sprintf('sub-GoalSwitching%03d', subject_id);
session_label = 'ses-1';

preprocess_dir = '/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/fmriprep-23p1p3';
output_dir = '/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs/';
mask_dir = '/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote/masks/';
events_dir = fullfile(output_dir, event_name);
results_dir = fullfile(output_dir, 'bms', [event_name '_B'], subject_label);
mask_file = fullfile(mask_dir, mask_name);

% Existing participant/event SPM results are deleted and recreated by this script.
if exist(results_dir, 'dir')
    rmdir(results_dir, 's');
end
mkdir(results_dir);


matlabbatch{1}.spm.stats.fmri_spec.dir = {results_dir};
matlabbatch{1}.spm.stats.fmri_spec.timing.units = 'secs';
matlabbatch{1}.spm.stats.fmri_spec.timing.RT = 1.12;
matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t = 16;
matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = 8;

n_runs = 6;
for run_idx = 1:n_runs

    func_dir = fullfile(preprocess_dir, subject_label, session_label, 'func');
    nii_gz_name = sprintf('%s_%s_task-gs_run-%d_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz', ...
                          subject_label, session_label, run_idx);
    
    gz_path = fullfile(func_dir, nii_gz_name);
    nii_file = erase(nii_gz_name, '.gz');
    full_path = fullfile(func_dir, nii_file);

    if ~exist(full_path, 'file')
        fprintf('Unzipping: %s\n', gz_path);
        gunzip(gz_path, func_dir);
    end
    smoothed_nii_file = fullfile(func_dir, ['s5' nii_file]);
    if ~exist(smoothed_nii_file, 'file')
        smooth_batch{1}.spm.spatial.smooth.data = {full_path};
        smooth_batch{1}.spm.spatial.smooth.fwhm = [5 5 5];
        smooth_batch{1}.spm.spatial.smooth.dtype = 0;
        smooth_batch{1}.spm.spatial.smooth.im = 0;
        smooth_batch{1}.spm.spatial.smooth.prefix = 's5';

        fprintf('Smoothing: %s\n', full_path);
        spm_jobman('run', smooth_batch);
    end

    V = spm_vol(smoothed_nii_file);
    n_vols = numel(V);
    scan_list = cell(n_vols,1);
    for i = 1:n_vols
        scan_list{i} = [smoothed_nii_file ',' num2str(i)];
    end
    
    matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).scans = scan_list;

    events_path = fullfile(events_dir, sprintf('%s/run_%d.tsv', subject_label, run_idx));
    T = readtable(events_path, 'FileType', 'text', 'Delimiter', '\t');

    if ismember('run', T.Properties.VariableNames)
        T = T(T.run == run_idx, :);
    end

    conds = unique(T.trial_type);
    for c = 1:length(conds)
        cond_name = conds{c};
        idx = strcmp(T.trial_type, cond_name);
        
        matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).name = cond_name;
        matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).onset = T.onset(idx);
        matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).duration = T.duration(idx);
        matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).orth = 0;
        
        if ismember('modulation', T.Properties.VariableNames)
            matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).tmod = 0;
            matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).pmod(1).name = 'modulation';
            matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).pmod(1).param = T.modulation(idx);
            matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).cond(c).pmod(1).poly = 1;
        end
    end

    matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).multi = {''};
    matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).regress = struct('name', {}, 'val', {});
    % No external motion/confound file is supplied in this batch configuration.
    matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).multi_reg = {''};
    matlabbatch{1}.spm.stats.fmri_spec.sess(run_idx).hpf = 128;
end

matlabbatch{1}.spm.stats.fmri_spec.fact = struct('name', {}, 'levels', {});
matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
matlabbatch{1}.spm.stats.fmri_spec.volt = 1;
matlabbatch{1}.spm.stats.fmri_spec.global = 'None';
matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0.8;
% This assignment uses the fixed striatal mask below, not the mask_file argument assembled
% above.
matlabbatch{1}.spm.stats.fmri_spec.mask = {'/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote/masks/chosen_goal_value_prev_outcome_striatum.nii'};
matlabbatch{1}.spm.stats.fmri_spec.cvi = 'AR(1)';

matlabbatch{2}.spm.stats.fmri_est.spmmat(1) = ...
    cfg_dep('fMRI model specification: SPM.mat File', ...
    substruct('.','val', '{}',{1}, '.','val', '{}',{1}, '.','val', '{}',{1}), ...
    substruct('.','spmmat'));
matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.space.volume.block_type = 'Slices';
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.signal = 'UGL';
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.ARP = 3;
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.noise.UGL = 1;
% Save LogEv.nii for the subsequent group Bayesian model comparison.
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.LogEv = 'Yes';
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.anova.first = 'Yes';
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.anova.second = 'Yes';
matlabbatch{2}.spm.stats.fmri_est.method.Bayesian.gcon = struct('name', {}, 'convec', {});

spm_jobman('run', matlabbatch(1:2));



stats_dir = matlabbatch{1}.spm.stats.fmri_spec.dir{1};
S = load(fullfile(stats_dir,'SPM.mat'),'SPM');
SPM = S.SPM;

names = SPM.xX.name;

is_sess1   = contains(names,'Sn(1)');
is_const   = contains(names,'constant');          % session mean
is_motion  = startsWith(names,'R');               % typical motion/outlier prefix
task_mask1 = is_sess1 & ~is_const & ~is_motion;   % only condition/pmod regressors

sess1_names = names(task_mask1);

pmod_name   = 'modulation';                    % you set this in the batch

% cond_name has been reassigned inside the condition loop; this uses its current value.
target_mask = contains(sess1_names, cond_name) & contains(sess1_names, [pmod_name '^1']);


w1 = zeros(1, numel(sess1_names));
w1(target_mask) = 1;              % or any weights you need
if nnz(target_mask) > 1
    w1(target_mask) = w1(target_mask) / nnz(target_mask);
end

fprintf('Per-session task regressors (len=%d)\n', numel(sess1_names));
disp(sess1_names(target_mask));    % show which columns will be non-zero


matlabbatch_con = [];
matlabbatch_con{1}.spm.stats.con.spmmat(1) = ...
    cfg_dep('Model estimation: SPM.mat File', ...
    substruct('.','val', '{}',{2}, '.','val', '{}',{1}, '.','val', '{}',{1}), ...
    substruct('.','spmmat'));
matlabbatch_con{1}.spm.stats.con.consess{1}.tcon.name = event_name;
matlabbatch_con{1}.spm.stats.con.consess{1}.tcon.weights = w1;  % Adjust weights as needed
matlabbatch_con{1}.spm.stats.con.consess{1}.tcon.sessrep = 'replsc';
matlabbatch_con{1}.spm.stats.con.delete = 0;


fprintf('Running SPM batch for subject %d...\n', subject_id);
spm_jobman('run', matlabbatch_con);
fprintf('Completed SPM batch for subject %d\n', subject_id);


end



