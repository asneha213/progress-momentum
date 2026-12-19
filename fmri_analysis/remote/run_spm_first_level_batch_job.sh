#!/bin/bash
# Pass subject, event, condition, and mask arguments to the SPM batch; MATLAB errors produce a
# failing exit status.
#SBATCH --chdir=/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/remote/
#SBATCH --job-name=spm_firstlevel
#SBATCH --output=logs/spm_output_%j.log
#SBATCH --error=logs/spm_error_%j.log
#SBATCH --time=12:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=1

module load matlab/r2021a

SUBJECT_ID=$1
EVENT_NAME=$2
COND_NAME=$3
MASK_NAME=$4



matlab -nodisplay -nosplash -r "try; spm_first_level_batch_job($SUBJECT_ID, '$EVENT_NAME', '$COND_NAME', '$MASK_NAME'); catch ME; disp(getReport(ME)); exit(1); end; exit;" > logs/log_${SUBJECT_ID}_${EVENT_NAME}.log 2>&1

