#!/bin/bash
# Compare the two configured SPM model-evidence sets; candidate order follows model_names.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote/
#SBATCH --job-name=spm_firstlevel
#SBATCH --output=logs/spm_output_%j.log
#SBATCH --error=logs/spm_error_%j.log
#SBATCH --time=60:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=4

module load matlab/r2021a


model_names="{'chosen_goal_value_momentum', 'chosen_goal_progress'}"
folder_name="chosen_goal_value_two_models"

matlab -nodisplay -nosplash -r "try; bms_group_level_job('$folder_name', $model_names); catch ME; disp(getReport(ME)); exit(1); end; exit;" > logs/bms_log_2.log 2>&1



