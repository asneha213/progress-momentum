#!/bin/bash
# Submit both timing variants for subjects 11 through 42. Despite the filename, the current
# MATLAB batch leaves multi_reg empty.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote
#SBATCH --job-name=process_subject
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=200GB
#SBATCH --time=01:00:00

for subject in {11..42}
do
    sbatch run_spm_first_level_batch_job.sh $subject "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance" "chosen_goal_value_at_outcome_onset_time" "chosen_goal_value_prev_outcome_striatum.nii.gz"
    sbatch run_spm_first_level_batch_job.sh $subject "composite_goal_subgoal_events_at_goal_action_prev_outcome_onset_with_switch_perseverance" "chosen_goal_value_at_prev_outcome_onset_time" "chosen_goal_value_prev_outcome_striatum.nii.gz"
done

