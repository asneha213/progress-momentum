#!/bin/bash
# Cache ROI-average BOLD at TR resolution for one participant without producing the final
# aligned figure.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=vmpfc_tr_cache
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
FMRI_OUTPUTS=${FMRI_OUTPUTS:-"/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs"}
TR_CACHE_DIR=${TR_CACHE_DIR:-"${FMRI_OUTPUTS}/cache/vmpfc_switch_profile/tr_timeseries"}
OPTIONS=${OPTIONS:-""}

mkdir -p "$TR_CACHE_DIR" batch/logs2

echo "Precomputing ${ROI} TR cache for subject ${SUBJECT_ID}"
echo "TR cache dir: ${TR_CACHE_DIR}"

/home/saenugu/.conda/envs/goals_fmri/bin/python extract_plot_vmpfc_switch_profile.py \
  --profile-type precompute_tr_cache \
  --epoch "$EPOCH" \
  --roi "$ROI" \
  --roi-radius "$ROI_RADIUS" \
  --space "$SPACE" \
  --tr-cache-dir "$TR_CACHE_DIR" \
  --subjects "$SUBJECT_ID" \
  $OPTIONS
