#!/usr/bin/env bash
# Run joint-epoch encoding cross-validation for one participant and save participant-only
# outputs.
#SBATCH --job-name=task_encoding_joint_cv_sub
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri
#SBATCH --output=/home/saenugu/Projects/goal-switching-fmri/task_encoding_joint_cv_%A_%a.out
#SBATCH --error=/home/saenugu/Projects/goal-switching-fmri/task_encoding_joint_cv_%A_%a.err
#SBATCH --array=0-28
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=24:00:00
set -euo pipefail
: "${SLURM_ARRAY_JOB_ID:?Submit with sbatch}"
: "${SLURM_ARRAY_TASK_ID:?Expected array task ID}"
# Use the explicit included-participant list; IDs are not a consecutive array index.
subjects=(10 11 12 13 14 15 16 17 18 19 20 21 24 25 26 28 29 30 31 32 33 34 35 36 37 38 39 41 42)
sid="${subjects[$SLURM_ARRAY_TASK_ID]}"
CV_PYTHON="${CV_PYTHON:-/home/saenugu/.conda/envs/goals_fmri/bin/python}"
CV_ROOT="${CV_ROOT:-/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/task_encoding_joint_cv_29_array_${SLURM_ARRAY_JOB_ID}}"
# Keep numerical libraries single-threaded within each scheduled participant job.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd /home/saenugu/Projects/goal-switching-fmri
printf -v subject_dir 'sub-%03d' "$sid"
echo "Array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: subject $sid on $(hostname)"
echo "Output root: $CV_ROOT"
exec "$CV_PYTHON" -u fmri_analysis/compare_task_encoding_cv.py \
  "$@" --epochs joint --subjects "$sid" --subject-only --out "$CV_ROOT/$subject_dir"
