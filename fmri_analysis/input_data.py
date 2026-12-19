# Resolve participant/run filenames in fMRIPrep derivatives and load images or task design
# files. These helpers read existing preprocessing outputs; they do not run fMRIPrep.
from nilearn import image
from fmri_datautils import *


class InputSubject:
    def __init__(self, subject_id):
        self.subject_id = subject_id
        self.bold_dir = self.get_subject_preprocessed_bold_dir()
        self.anat_dir = self.get_subject_anat_dir()

    def get_subject_preprocessed_bold_dir(self):
        sub_str = '0' + str(self.subject_id)
        return FMRI_DERIVATIVES + 'sub-GoalSwitching' + str(sub_str) + '/ses-1/func/'

    def get_subject_anat_dir(self):
        sub_str = '0' + str(self.subject_id)
        return FMRI_DERIVATIVES + 'sub-GoalSwitching' + str(sub_str) + '/ses-1/anat/'

    def bold_img(self, run, space="MNI"):
        run_str = 'sub-GoalSwitching' + '0' + str(self.subject_id) + '_ses-1_task-gs_run-' + str(run)
        if space == 'MNI':
            ni_file = self.bold_dir + run_str + '_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz'
        elif space == 'T1w':
            ni_file = self.bold_dir + run_str + '_space-T1w_desc-preproc_bold.nii.gz'
        print(ni_file)
        img = image.load_img(ni_file)
        return img


    def mask_img(self, run, space="MNI"):
        run_str = 'sub-GoalSwitching' + '0' + str(self.subject_id) + '_ses-1_task-gs_run-' + str(run)

        if space == 'MNI':
            ni_file = self.bold_dir + run_str + '_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz'
        elif space == 'T1w':
            ni_file = self.bold_dir + run_str + '_space-T1w_desc-brain_mask.nii.gz'
        mask_img = image.load_img(ni_file)
        return mask_img


    def design_file(self, run):
        sub_str = 'scan_0' + str(self.subject_id)
        fmri_sub_dir = next((element for element in FMRI_SUBJECT_LIST if element.startswith(sub_str)), None)
        fmri_sub_path = FMRI_SUB_BEHAVIOR + fmri_sub_dir + '/'
        if run < 4:
            design_file = fmri_sub_path + "main_task_session_1.json"
        else:
            design_file = fmri_sub_path + "main_task_session_2.json"
        with open(design_file, 'r') as f:
            design = json.load(f)
        return design


def get_subject_preprocessed_bold_dir(subject_id):

    sub_str = '0' + str(subject_id)
    return FMRI_DERIVATIVES + 'sub-GoalSwitching' + str(sub_str) + '/ses-1/func/'

def run_string(subject_id, run):

    sub_str = 'sub-GoalSwitching' + '0' + str(subject_id)
    return sub_str, sub_str + '_ses-1_task-gs_run-' + str(run)


