# Participant GLM stage: combine fMRIPrep BOLD with the selected event design, save fitted
# models, and derive contrast maps. Independent runs and concatenated run--1 models use
# different downstream inputs.
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import load_img, concat_imgs
from nilearn.glm.contrasts import compute_fixed_effects

from design_matrices import DesignMatrices
from event_recorder import get_contrast_name

from input_data import *

import argparse
import joblib
import pandas as pd

import sys


MODEL_COMPARISON_EVENT_PREFIX = (
    "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_progress"
)
MODEL_COMPARISON_PROGRESS_EVENT = (
    "composite_goal_subgoal_events_with_progress_at_goal_action_outcome_onset_with_switch_perseverance"
)
MODEL_COMPARISON_MODEL_NAMES = {
    "momentum_learn_alt_goal",
    "momentum",
    "momentum_with_pros_subgoal",
    "momentum_with_pers_subgoal",
    "prospective",
    "td_persistence",
    "retrospective",
    "progress",
}


def is_model_comparison_event(event):
    if event == MODEL_COMPARISON_EVENT_PREFIX:
        return True
    if event == MODEL_COMPARISON_PROGRESS_EVENT:
        return True
    prefix = MODEL_COMPARISON_EVENT_PREFIX + "_"
    if not event.startswith(prefix):
        return False
    model_name = event[len(prefix):]
    return model_name in MODEL_COMPARISON_MODEL_NAMES


# None requests six independent fits; -1 requests a single concatenated fit.
def run_arg_for_event(event, run_mode):
    if run_mode == "independent":
        return None
    if run_mode == "composite":
        return -1
    if run_mode != "auto":
        raise ValueError("run_mode must be one of 'auto', 'independent', or 'composite'.")
    return None if is_model_comparison_event(event) else -1


class FirstLevel:
    def __init__(self, tr=1.12, smoothing=5, space='MNI'):

        smoothing = float(smoothing)
        self.smoothing = int(smoothing) if smoothing.is_integer() else smoothing
        self.tr = tr
        self.space = space

    # Create or reload the participant GLM, then save it with the exact design matrix used for
    # fitting.
    def compute_summary_stats(self, subject_id, run, event, load_glm=False):

        if run == -1:
            bold_images = []
            for run in range(1, 7):
                input_subject = InputSubject(subject_id)
                ni_img = input_subject.bold_img(run, space=self.space)
                bold_images.append(ni_img)
            ni_img = concat_imgs(bold_images)
            run = -1
        else:
            input_subject= InputSubject(subject_id)
            ni_img = input_subject.bold_img(run, space=self.space)

        design_matrices = DesignMatrices(subject_id=subject_id)
        dm, events_df = design_matrices.get_design_matrix(run, event)

        sub_str, run_str = run_string(subject_id, run)


        if load_glm:
            fmri_glm_run = joblib.load(FMRI_OUTPUTS + event + "/" + sub_str + "/" + run_str + '_fwhm-' + str(self.smoothing) + '_glm.pkl')
        else:
            self.fmri_glm = FirstLevelModel(
                t_r=self.tr,
                drift_model="cosine",
                signal_scaling=False,
                minimize_memory=False,
                high_pass=0.01,
                smoothing_fwhm=self.smoothing,

            )
            fmri_glm_run = self.fmri_glm.fit(ni_img, design_matrices=dm)

        run_out_dir = FMRI_OUTPUTS  + event + "/" + sub_str + "/"
        if not os.path.exists(run_out_dir):
            os.makedirs(run_out_dir)

        joblib.dump(fmri_glm_run, run_out_dir + run_str + '_fwhm-' + str(self.smoothing) + '_glm.pkl')
        dm.to_csv(run_out_dir + run_str + '_design_matrix.csv')

    def compute_summary_stats_all_runs(self, subject_id, event, load_glm=False):
        for run in range(1, 7):
            self.compute_summary_stats(subject_id, run, event, load_glm=load_glm)

    # Build contrast weights in saved-design order and export effect, variance, and test-
    # statistic maps.
    def compute_contrast(self, subject_id, event, contrast, composite=False):
        """
        Contrast is a tuple ([trial_type_1, trial_type_2], [1, 0])
        """
        if composite:
            run_range = [-1]
        else:
            run_range = range(1, 7)

        for run in run_range:
            sub_str, run_str = run_string(subject_id, run)
            run_out_dir = FMRI_OUTPUTS +  event + "/" + sub_str + "/"
            dm = pd.read_csv(run_out_dir + run_str + '_design_matrix.csv', index_col=0)
            fmri_glm_run = joblib.load(run_out_dir + run_str + '_fwhm-' + str(self.smoothing) + '_glm.pkl')
            dm_columns = dm.columns.tolist()
            list_regressors = [x for x in dm_columns if 'drift' not in x and 'constant' not in x]
            dm = dm[list_regressors]
            contrast_indices = [dm.columns.tolist().index(trial_type) for trial_type in contrast[0]]
            contrast_val = [0] * len(list_regressors)
            for i, index in enumerate(contrast_indices):
                contrast_val[index] = contrast[1][i]
            print(run, contrast[0], contrast_val)

            contrast_name = get_contrast_name(contrast)      

            output_dir = FMRI_OUTPUTS + event  + "/" + sub_str + "/" + contrast_name + "/"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            summary_stats = fmri_glm_run.compute_contrast(
                [contrast_val],
                output_type="all",
            )

            summary_stats["z_score"].to_filename(output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_z_score.nii.gz')
            summary_stats["effect_size"].to_filename(output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_effect_size.nii.gz')
            summary_stats["stat"].to_filename(output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_stat.nii.gz')
            summary_stats["effect_variance"].to_filename(output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_effect_variance.nii.gz')
            summary_stats["p_value"].to_filename(output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_p_value.nii.gz')


    def run_contrasts(self, subject_id, event, run=None):
        if run is not None:
            self.compute_summary_stats(subject_id, run, event)
        else:
            self.compute_summary_stats_all_runs(subject_id, event)


    # Combine run-level effects within a participant before group analysis; preserve the
    # existing subject-31 run exclusion.
    def collate_contrast_maps_across_runs(self, subject_id, event, contrast, composite=False):
        contrast_name = get_contrast_name(contrast)
        sub_str, run_str = run_string(subject_id, 1)
        output_dir = FMRI_OUTPUTS + event  + "/" + sub_str + "/" + contrast_name + "/"

        contrast_imgs = []
        variance_imgs = []

        if composite is False:
            if subject_id == 31:
                range_runs = range(2, 7)
            else:
                range_runs = range(1, 7)
        else:
            range_runs = [-1]


        for run in range_runs:
            sub_str, run_str = run_string(subject_id, run)
            effect_size_filename = output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_effect_size.nii.gz'
            effect_size_img = load_img(effect_size_filename)
            contrast_imgs.append(effect_size_img)

            effect_variance_filename = output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_effect_variance.nii.gz'
            effect_variance_img = load_img(effect_variance_filename)
            variance_imgs.append(effect_variance_img)


        fixed_fx_contrast, fixed_fx_variance, fixed_fx_stat = compute_fixed_effects(contrast_imgs, variance_imgs)

        fixed_fx_contrast.to_filename(output_dir + 'fixed_fx_contrast.nii.gz')
        fixed_fx_variance.to_filename(output_dir + 'fixed_fx_variance.nii.gz')
        fixed_fx_stat.to_filename(output_dir + 'fixed_fx_stat.nii.gz')
        
        return fixed_fx_contrast, fixed_fx_variance, fixed_fx_stat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run first-level GLMs.")
    parser.add_argument("subject_id", type=int)
    parser.add_argument("event")
    parser.add_argument(
        "--run-mode",
        choices=["auto", "independent", "composite"],
        default="auto",
        help=(
            "auto runs model-comparison events as independent run GLMs and "
            "other composite events as run--1 all-runs GLMs."
        ),
    )
    parser.add_argument("--smoothing", type=float, default=5)
    parser.add_argument("--space", default="MNI")
    args = parser.parse_args()

    subject_id = args.subject_id
    event = args.event
    print("Subject_id", subject_id)

    run = run_arg_for_event(event, args.run_mode)
    mode_label = "independent run GLMs" if run is None else "run--1 all-runs GLM"
    print(f"Running {mode_label} for event: {event}")
    FirstLevel(smoothing=args.smoothing, space=args.space).run_contrasts(subject_id, event, run=run)
