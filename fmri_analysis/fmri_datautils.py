# Imaging paths, acquisition constants, and included participants. FMRI_OUTPUTS controls GLM
# products, while CACHE_DIR identifies imaging-derived caches; neither is automatically
# redirected by copying this code.
import os
import pickle
import platform

import numpy as np
import json

if (platform.node().startswith('Snehas-MacBook-Air') or (platform.node().startswith('Mac'))):
    FMRI_DERIVATIVES = '/Users/hypatia/Caltech/gs-remote/goal-switching/fw_subjects/data_bids/derivatives/fmriprep-23p1p3/'
    FMRI_SUB_BEHAVIOR ='/Users/hypatia/Caltech/goal-switching-fmri/fmri/subject_data/'
    FMRI_BEHAVIOR = '/Users/hypatia/Caltech/goal-switching-fmri/analysis/'
    FIGURES = '/Users/hypatia/Caltech/goal-switching-fmri/papers/hierarchical-goal-selection/GoalSwitching-FMRI/figures/'
    FMRI_OUTPUTS = '/Users/hypatia/Caltech/data/outputs/'
    CACHE_DIR = '/Users/hypatia/Caltech/data/outputs/cache/'

elif platform.node() == 'labrador.caltech.edu':
    FMRI_DERIVATIVES = '/export/home/saenugu/data/goal-switching-bold/'
    FMRI_SUB_BEHAVIOR = '/export/home/saenugu/goal-switching-fmri/fmri/subject_data/'
    FMRI_OUTPUTS = '/export/home/saenugu/data/outputs/'
    FIGURES = FMRI_OUTPUTS + 'figures/'
    FMRI_BEHAVIOR = '/export/home/saenugu/goal-switching-fmri/analysis/'
    VISUAL_ROIS = '/export/home/saenugu/goal-switching-fmri/fmri_analysis/atlas/probatlas_v4/ProbAtlas_v4/subj_vol_all/'
    ATLAS_DIR = '/export/home/saenugu/goal-switching-fmri/fmri_analysis/atlas/'
    VMPFC_CHASE_HBM = ATLAS_DIR + "Chase_HBM_2020/"
else:
    FMRI_DERIVATIVES = '/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/fmriprep-23p1p3/'
    FMRI_SUB_BEHAVIOR = '/home/saenugu/Projects/goal-switching-fmri/fmri/subject_data/'
    FMRI_OUTPUTS = '/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs/'
    FIGURES = FMRI_OUTPUTS + 'figures/'
    FMRI_BEHAVIOR = '/home/saenugu/Projects/goal-switching-fmri/analysis/'
    VISUAL_ROIS = '/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/atlas/probatlas_v4/ProbAtlas_v4/subj_vol_all/'
    ATLAS_DIR = '/home/saenugu/Projects/goal-switching-fmri/fmri_analysis/atlas/'
    VMPFC_CHASE_HBM = ATLAS_DIR + "Chase_HBM_2020/"
    CACHE_DIR = '/resnick/groups/ODohertylab/saenugu/goal-switching/fw_subjects/data_bids/derivatives/outputs/cache/'


# Prefer the public behavioral release; an explicit environment path takes precedence.
_bundled_behavior = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'behavioral'))
if os.path.isdir(_bundled_behavior):
    FMRI_SUB_BEHAVIOR = _bundled_behavior + '/'
if os.environ.get('GOAL_SWITCHING_BEHAVIOR_ROOT'):
    FMRI_SUB_BEHAVIOR = os.path.abspath(os.path.expanduser(os.environ['GOAL_SWITCHING_BEHAVIOR_ROOT'])) + '/'

FMRI_SUBJECT_LIST = os.listdir(FMRI_SUB_BEHAVIOR)

ACTIVE_SUBJECT_IDS = list(set(np.arange(10, 43)) - set(np.array([22, 23, 27, 40])))


ACTIVE_PREPROCESSED = ACTIVE_SUBJECT_IDS

FMRI_INFO = {
    "t_r": 1.12,
    "n_scans": 650,
    "n_runs": 6,
    "n_sessions": 2,
}


def load_fmri_data(subject_id, run_num, run_data=False):
   
    sub_str = 'scan_0' + str(subject_id)

    fmri_sub_dir = next((element for element in FMRI_SUBJECT_LIST if element.startswith(sub_str)), None)
    fmri_sub_path = FMRI_SUB_BEHAVIOR + fmri_sub_dir + '/'

    if not run_data:
        data_pkl = fmri_sub_path + 'sub-' + str(subject_id) + '_run-' + str(run_num) + '_data.pkl'
        with open(data_pkl, 'rb') as f:
            data = pickle.load(f)
        return data
    else:
        run_data_pkl = fmri_sub_path + 'sub-' + str(subject_id) + '_run-' + str(run_num) + '_run_data.pkl'
        with open(run_data_pkl, 'rb') as f:
            run_data = pickle.load(f)

        return run_data

        
def get_run_start_time(subject_id, run_num):
    """
    Returns the start time of the run in seconds.
    """
    subject_data = load_fmri_data(subject_id, run_num)
    run_start_time = subject_data['run_start_time']
    return run_start_time

def collate_subject_fmri_data_across_runs(subject_id, session_num):
    data = {}
    data['GoalSwitching'] = {}
    data['run_start_times'] = []
    data['run_end_times'] = []
    data['run_block_nums']  = []
    data['session_info'] = []

    if session_num == 0:
        runs = range(1, 4)
    elif session_num == 1:
        runs = range(4, 7)

    for run_num in runs:
        run_data = load_fmri_data(subject_id, run_num)
        data['GoalSwitching'].update(run_data['GoalSwitching'])
        data['run_start_times'].append(run_data['run_start_time'])
        data['run_end_times'].append(run_data['run_end_time'])
        data['run_block_nums'].append(run_data['GoalSwitching'].keys())

    return data


def get_subject_data_from_id(experiment, sub_path, data_type='fmri'):
    if data_type == 'online':
        data_dir = "../data/experiment_" + str(experiment) + "/"
        sub_path = data_dir + sub_path + ".json"
        fp = open(sub_path)
        return json.load(fp)
    elif data_type == 'fmri':
        data = {}
        data_0 = collate_subject_fmri_data_across_runs(sub_path, session_num=0)
        data_1 = collate_subject_fmri_data_across_runs(sub_path, session_num=1)

        data['GoalSwitching'] = data_0['GoalSwitching']
        for key in data_1['GoalSwitching']:
            data['GoalSwitching'][str(int(key) + 6)] = data_1['GoalSwitching'][key]

        return data


if __name__ == "__main__":

    subject_id = 10
    run_num = 6
    data = load_fmri_data(subject_id, run_num)
    print(data)