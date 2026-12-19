% SPM group evidence pipeline: read matched participant LogEv.nii maps for every candidate and
% run random-effects Bayesian model selection.


function bms_group_level_job(folder_name, model_names)

    addpath('/home/saenugu/Downloads/spm/spm');
    spm('defaults', 'FMRI');
    spm_jobman('initcfg');
    fprintf('SPM initialized successfully.\n');

    bms_dir = '/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs/bms';
    outdirname = sprintf('group_bms_%s', folder_name);
    output_dir = fullfile(bms_dir, outdirname);
    base_path = "/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs/";
    mask_file_path = "/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote/masks/chosen_goal_value_prev_outcome_striatum.nii"
    fprintf('mask_file_path: %s\n', mask_file_path);

    n_models = numel(model_names);

    % Discover participants from the first model, then require a LogEv image for every candidate
    % model.
    first_model_dir = fullfile(bms_dir, model_names{1});
    subject_dirs = dir(fullfile([first_model_dir '_B'], 'sub-*'));
    subject_dirs = subject_dirs([subject_dirs.isdir]); % Keep only directories

    subject_ids = {subject_dirs.name};
    n_subjects = length(subject_ids);

    fprintf('Found %d subjects:\n', n_subjects);
    for i = 1:n_subjects
        fprintf('  %s\n', subject_ids{i});
    end

    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end


    clear matlabbatch;
    matlabbatch{1}.spm.stats.bms_map.inference.dir = {output_dir};

    sess_i = 0;

    for subj = 1:n_subjects
        subject_id = subject_ids{subj};
        model_files = cell(n_models, 1);
        missing = false;

        for m = 1:n_models
            model_dir = fullfile(bms_dir, model_names{m});
            model_file = fullfile([model_dir '_B'], subject_id, 'LogEv.nii');
            file_info = dir(model_file);
            if ~exist(model_file, 'file')
                warning('Model file not found for %s (model %s): %s', subject_id, model_names{m}, model_file);
                missing = true;
                break;
            end
            file_size_bytes = file_info.bytes;
            fprintf('File size: %d bytes\n', file_size_bytes);


            model_files{m} = model_file;
        end
        % Exclude the entire participant when any candidate model is missing so comparisons stay
        % paired.
        if missing
            continue; % skip subject entirely
         end

         sess_i = sess_i + 1;
         disp('--- DEBUG ---');
            disp(model_files);
            whos model_files
            disp(cellfun(@class, model_files, 'UniformOutput', false))
            fprintf('iscellstr = %d\n', iscellstr(model_files));


        matlabbatch{1}.spm.stats.bms_map.inference.sess_map{sess_i}.mod_map = model_files;
    end

    matlabbatch{1}.spm.stats.bms_map.inference.mod_name = model_names;

    % Run random-effects model inference within the configured mask.
    matlabbatch{1}.spm.stats.bms_map.inference.method_maps = 'RFX';  % Random effects
    matlabbatch{1}.spm.stats.bms_map.inference.out_file = 1;         % Save output files
    matlabbatch{1}.spm.stats.bms_map.inference.mask = cellstr(mask_file_path);
    matlabbatch{1}.spm.stats.bms_map.inference.nsamp = '1e6';        % Number of samples


    fprintf('\nRunning BMS analysis for %d subjects and %d models...\n', n_subjects, n_models);
    fprintf('Output directory: %s\n', output_dir);

    spm_jobman('run', matlabbatch);

    fprintf('\nBMS analysis completed!\n');
    fprintf('Results saved in: %s\n', output_dir);

end

