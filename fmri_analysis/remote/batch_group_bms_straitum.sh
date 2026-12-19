#!/bin/bash
# Compare current- versus previous-outcome SPM model evidence using the configured striatal
# analysis.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote/
#SBATCH --job-name=spm_firstlevel
#SBATCH --output=logs/spm_output_%j.log
#SBATCH --error=logs/spm_error_%j.log
#SBATCH --time=60:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=4

module load matlab/r2021a


model_names="{'composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance', 'composite_goal_subgoal_events_at_goal_action_prev_outcome_onset_with_switch_perseverance'}"
folder_name="prospective_retrospective_striatum"

matlab -nodisplay -nosplash -r "try; bms_group_level_job('$folder_name', $model_names); catch ME; disp(getReport(ME)); exit(1); end; exit;" > logs/bms_log_0.log 2>&1



