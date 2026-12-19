#!/bin/bash
# Extract trialwise ROI beta summaries for one participant into its own cache directory.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=vmpfc_beta_sub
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

EPOCH=${EPOCH:-"goal"}
ROI=${ROI:-"central_vmpfc"}
ROI_RADIUS=${ROI_RADIUS:-5}
SERIES_TYPE=${SERIES_TYPE:-"lsa"}
SPACE=${SPACE:-"MNI"}
BETA_EVENT=${BETA_EVENT:-"beta_series_goal_action_current_outcome"}
FMRI_OUTPUTS=${FMRI_OUTPUTS:-"/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs"}
FORCE=${FORCE:-0}
OPTIONS=${OPTIONS:-""}

SUB_CACHE_DIR="${FMRI_OUTPUTS}/cache/vmpfc_switch_profile/goal_subject_caches/sub-${SUBJECT_ID}"
FORCE_ARG=""
if [ "$FORCE" = "1" ]; then
  FORCE_ARG="--force"
fi

mkdir -p "$SUB_CACHE_DIR" batch/logs2

echo "Extracting ${ROI} ${EPOCH}-onset beta cache for subject ${SUBJECT_ID}"
echo "Subject cache dir: ${SUB_CACHE_DIR}"

/home/saenugu/.conda/envs/goals_fmri/bin/python extract_plot_vmpfc_switch_profile.py \
  --extract \
  --profile-type activation \
  --epoch "$EPOCH" \
  --roi "$ROI" \
  --roi-radius "$ROI_RADIUS" \
  --series-type "$SERIES_TYPE" \
  --space "$SPACE" \
  --beta-event "$BETA_EVENT" \
  --cache-dir "$SUB_CACHE_DIR" \
  --subjects "$SUBJECT_ID" \
  $FORCE_ARG \
  $OPTIONS
