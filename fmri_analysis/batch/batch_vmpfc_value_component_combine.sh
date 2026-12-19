#!/bin/bash
# Submit aggregation of existing participant component CSVs; run after the participant jobs
# finish.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis
#SBATCH --job-name=submit_vmpfc_value_combine
#SBATCH --output=batch/logs2/%j.out
#SBATCH --error=batch/logs2/%j.err
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4GB
#SBATCH --time=00:10:00

mkdir -p batch/logs2

# Submit the worker with these environment settings; submission does not wait for completion.
sbatch \
  --export=EPOCH="${EPOCH:-outcome}",ROI="${ROI:-central_vmpfc}",ROI_RADIUS="${ROI_RADIUS:-5}",SPACE="${SPACE:-MNI}",MODEL_CSV="${MODEL_CSV:-../all_subjects_model_parameters_fmri.csv}",OUTPUT_STEM="${OUTPUT_STEM:-central_vmpfc_outcome_value_component_switch_aligned}",COMPONENT_GLOB="${COMPONENT_GLOB:-}",OPTIONS="${OPTIONS:-}" \
  batch/run_vmpfc_value_component_combine.sh
