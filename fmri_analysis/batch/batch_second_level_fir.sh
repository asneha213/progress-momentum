#!/bin/bash
# Submit group FIR estimation and ROI-table export using environment-selected regressors and
# ROIs.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=submit_second_fir
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4GB
#SBATCH --time=00:30:00

EVENT=${EVENT:-"composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance"}
N_BINS=${N_BINS:-10}
ROIS=${ROIS:-"central_vmpfc"}
REGRESSORS=${REGRESSORS:-""}
EXTRA_ARGS=${EXTRA_ARGS:-""}

mkdir -p batch/logs2

# Submit the worker with these environment settings; submission does not wait for completion.
sbatch --export=EVENT="$EVENT",N_BINS="$N_BINS",ROIS="$ROIS",REGRESSORS="$REGRESSORS",EXTRA_ARGS="$EXTRA_ARGS" \
  batch/run_second_level_fir.sh
