#!/bin/bash
# Submit extraction/plotting for the configured vmPFC profile type.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=submit_vmpfc_switch
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4GB
#SBATCH --time=00:30:00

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

mkdir -p batch/logs2

# Submit the worker with these environment settings; submission does not wait for completion.
sbatch \
  --export=EPOCH="$EPOCH",ROI="$ROI",ROI_RADIUS="$ROI_RADIUS",SERIES_TYPE="$SERIES_TYPE",SPACE="$SPACE",BETA_EVENT="$BETA_EVENT",MODEL_CSV="$MODEL_CSV",WEIGHT_BY="$WEIGHT_BY",PROFILE_TYPE="$PROFILE_TYPE",SUBJECTS="$SUBJECTS",OPTIONS="$OPTIONS" \
  batch/run_vmpfc_switch_profile.sh
