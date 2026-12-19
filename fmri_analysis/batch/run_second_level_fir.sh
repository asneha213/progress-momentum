#!/bin/bash
# Run group FIR estimation; an empty REGRESSORS setting uses the Python script's default
# selection.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=second_fir
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=40GB
#SBATCH --time=04:00:00

EVENT=${EVENT:-"composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance"}
N_BINS=${N_BINS:-10}
ROIS=${ROIS:-"central_vmpfc"}
REGRESSORS=${REGRESSORS:-""}
EXTRA_ARGS=${EXTRA_ARGS:-""}

if [ -z "$REGRESSORS" ]; then
  /home/saenugu/.conda/envs/goals_fmri/bin/python second_level_fir.py \
    --event "$EVENT" \
    --n-bins "$N_BINS" \
    --rois $ROIS \
    $EXTRA_ARGS
else
  /home/saenugu/.conda/envs/goals_fmri/bin/python second_level_fir.py \
    --event "$EVENT" \
    --n-bins "$N_BINS" \
    --rois $ROIS \
    --regressors $REGRESSORS \
    $EXTRA_ARGS
fi
