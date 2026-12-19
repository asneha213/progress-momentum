#!/bin/bash
# Submit one ROI beta-cache extraction job per participant; array indices refer to positions in
# SUBJECTS.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=submit_goal_beta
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
  --export=SUBJECTS="$SUBJECTS",EPOCH="${EPOCH:-goal}",ROI="${ROI:-central_vmpfc}",ROI_RADIUS="${ROI_RADIUS:-5}",SERIES_TYPE="${SERIES_TYPE:-lsa}",SPACE="${SPACE:-MNI}",BETA_EVENT="${BETA_EVENT:-beta_series_goal_action_current_outcome}",FMRI_OUTPUTS="${FMRI_OUTPUTS:-/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs}",FORCE="${FORCE:-0}",OPTIONS="${OPTIONS:-}" \
  batch/run_vmpfc_beta_cache_subject.sh
