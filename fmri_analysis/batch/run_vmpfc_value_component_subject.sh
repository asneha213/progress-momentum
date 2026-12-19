#!/bin/bash
# Compute one participant's design-derived value component and save outputs with a participant-
# specific stem.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=vmpfc_value_sub
#SBATCH --output=batch/logs2/%A_%a.out
#SBATCH --error=batch/logs2/%A_%a.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24GB
#SBATCH --time=02:00:00

# Map array position to participant ID; a supplied SUBJECT_ID overrides this lookup.
SUBJECTS_ARRAY=(${SUBJECTS:-10 11 12 13 14 15 16 17 18 19 20 21 24 25 26 28 29 30 31 32 33 34 35 36 37 38 39 41 42})
IDX=${SLURM_ARRAY_TASK_ID:-0}
SUBJECT_ID=${SUBJECT_ID:-${SUBJECTS_ARRAY[$IDX]}}

EPOCH=${EPOCH:-"outcome"}
ROI=${ROI:-"central_vmpfc"}
ROI_RADIUS=${ROI_RADIUS:-5}
SPACE=${SPACE:-"MNI"}
MODEL_CSV=${MODEL_CSV:-"../all_subjects_model_parameters_fmri.csv"}
MODEL_NAME=${MODEL_NAME:-"momentum"}
TARGET_REGRESSOR=${TARGET_REGRESSOR:-"chosen_goal_value"}
EVENT_PREFIX=${EVENT_PREFIX:-"composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance"}
OUTPUT_STEM=${OUTPUT_STEM:-"central_vmpfc_outcome_value_component_switch_aligned"}
OPTIONS=${OPTIONS:-""}

echo "Computing value-related vmPFC component for subject ${SUBJECT_ID}"

/home/saenugu/.conda/envs/goals_fmri/bin/python extract_plot_vmpfc_switch_profile.py \
  --profile-type value_component \
  --plot \
  --epoch "$EPOCH" \
  --roi "$ROI" \
  --roi-radius "$ROI_RADIUS" \
  --space "$SPACE" \
  --model-csv "$MODEL_CSV" \
  --model-name "$MODEL_NAME" \
  --target-regressor "$TARGET_REGRESSOR" \
  --event-prefix "$EVENT_PREFIX" \
  --subjects "$SUBJECT_ID" \
  --output-stem "${OUTPUT_STEM}_sub-${SUBJECT_ID}" \
  $OPTIONS
