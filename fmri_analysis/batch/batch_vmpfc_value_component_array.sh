#!/bin/bash
# Submit per-participant extraction of a target regressor's fitted signal contribution.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=submit_vmpfc_value_sub
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4GB
#SBATCH --time=00:10:00

SUBJECTS=${SUBJECTS:-"10 11 12 13 14 15 16 17 18 19 20 21 24 25 26 28 29 30 31 32 33 34 35 36 37 38 39 41 42"}
N_SUBJECTS=$(echo "$SUBJECTS" | wc -w | tr -d ' ')
ARRAY_MAX=$((N_SUBJECTS - 1))

mkdir -p batch/logs2

# Submit the worker with these environment settings; submission does not wait for completion.
sbatch --array=0-${ARRAY_MAX} \
  --export=SUBJECTS="$SUBJECTS",EPOCH="${EPOCH:-outcome}",ROI="${ROI:-central_vmpfc}",ROI_RADIUS="${ROI_RADIUS:-5}",SPACE="${SPACE:-MNI}",MODEL_CSV="${MODEL_CSV:-../all_subjects_model_parameters_fmri.csv}",MODEL_NAME="${MODEL_NAME:-momentum}",TARGET_REGRESSOR="${TARGET_REGRESSOR:-chosen_goal_value}",EVENT_PREFIX="${EVENT_PREFIX:-composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance}",OUTPUT_STEM="${OUTPUT_STEM:-central_vmpfc_outcome_value_component_switch_aligned}",OPTIONS="${OPTIONS:-}" \
  batch/run_vmpfc_value_component_subject.sh
