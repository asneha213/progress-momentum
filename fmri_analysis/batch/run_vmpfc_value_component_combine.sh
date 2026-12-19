#!/bin/bash
# Combine existing participant trial-component CSVs into the configured profile output.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=vmpfc_value_combine
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12GB
#SBATCH --time=00:45:00

EPOCH=${EPOCH:-"outcome"}
ROI=${ROI:-"central_vmpfc"}
ROI_RADIUS=${ROI_RADIUS:-5}
SPACE=${SPACE:-"MNI"}
MODEL_CSV=${MODEL_CSV:-"../all_subjects_model_parameters_fmri.csv"}
OUTPUT_STEM=${OUTPUT_STEM:-"central_vmpfc_outcome_value_component_switch_aligned"}
COMPONENT_GLOB=${COMPONENT_GLOB:-"${OUTPUT_STEM}_sub-*_trial_components.csv"}
OPTIONS=${OPTIONS:-""}

/home/saenugu/.conda/envs/goals_fmri/bin/python extract_plot_vmpfc_switch_profile.py \
  --profile-type combine_value_component \
  --epoch "$EPOCH" \
  --roi "$ROI" \
  --roi-radius "$ROI_RADIUS" \
  --space "$SPACE" \
  --model-csv "$MODEL_CSV" \
  --output-stem "$OUTPUT_STEM" \
  --component-glob "$COMPONENT_GLOB" \
  $OPTIONS
