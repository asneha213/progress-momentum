#!/bin/bash
# Run the configured profile extraction and plotting together; PROFILE_TYPE selects which input
# products are used.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=vmpfc_switch
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=40GB
#SBATCH --time=04:00:00

EPOCH=${EPOCH:-"outcome"}
ROI=${ROI:-"central_vmpfc"}
ROI_RADIUS=${ROI_RADIUS:-5}
SERIES_TYPE=${SERIES_TYPE:-"lsa"}
SPACE=${SPACE:-"MNI"}
BETA_EVENT=${BETA_EVENT:-"beta_series_goal_action_current_outcome"}
MODEL_CSV=${MODEL_CSV:-"../all_subjects_model_parameters_fmri.csv"}
WEIGHT_BY=${WEIGHT_BY:-"event"}
PROFILE_TYPE=${PROFILE_TYPE:-"value_component"}
SUBJECTS=${SUBJECTS:-""}
OPTIONS=${OPTIONS:-""}

SUBJECT_ARGS=""
if [ -n "$SUBJECTS" ]; then
  SUBJECT_ARGS="--subjects $SUBJECTS"
fi

/home/saenugu/.conda/envs/goals_fmri/bin/python extract_plot_vmpfc_switch_profile.py \
  --extract \
  --plot \
  --epoch "$EPOCH" \
  --roi "$ROI" \
  --roi-radius "$ROI_RADIUS" \
  --series-type "$SERIES_TYPE" \
  --space "$SPACE" \
  --beta-event "$BETA_EVENT" \
  --model-csv "$MODEL_CSV" \
  --weight-by "$WEIGHT_BY" \
  --profile-type "$PROFILE_TYPE" \
  $SUBJECT_ARGS \
  $OPTIONS
