#!/usr/bin/env bash
# Collate joint-epoch encoding outputs from the specified array-job result directory.
#SBATCH --job-name=task_encoding_joint_cv_group
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri
#SBATCH --output=/home/saenugu/Projects/goal-switching-fmri/task_encoding_joint_cv_group_%j.out
#SBATCH --error=/home/saenugu/Projects/goal-switching-fmri/task_encoding_joint_cv_group_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
: "${1:?Usage: sbatch collate_task_encoding_joint_cv.sh ARRAY_JOB_ID}"
[[ "$1" =~ ^[0-9]+$ ]] || { echo 'ARRAY_JOB_ID must be numeric' >&2; exit 1; }
CV_PYTHON="${CV_PYTHON:-/home/saenugu/.conda/envs/goals_fmri/bin/python}"
CV_ROOT="${CV_ROOT:-/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/task_encoding_joint_cv_29_array_${1}}"
# Keep numerical libraries single-threaded within each scheduled participant job.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd /home/saenugu/Projects/goal-switching-fmri
exec "$CV_PYTHON" -u fmri_analysis/collate_task_encoding_cv.py --root "$CV_ROOT"
