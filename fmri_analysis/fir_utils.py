# Shared FIR naming and ROI conventions. Use these helpers in both fitting and plotting so
# delay-bin columns, contrast folders, and ROI identifiers agree.
import os
import re

import numpy as np
import pandas as pd
from nilearn import image
from nilearn.input_data import NiftiMasker

from fmri_datautils import FMRI_OUTPUTS
from roi_masks import ROIMasks, resample_mask_to_reference


DEFAULT_FIR_EVENT = (
    "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance"
)
DEFAULT_FIR_REGRESSORS = [
    "chosen_goal_value_at_goal_onset_time",
    "chosen_goal_value_at_action_onset_time",
    "chosen_goal_value_at_outcome_onset_time",
    "chosen_subgoal_value_at_goal_onset_time",
    "chosen_subgoal_value_at_action_onset_time",
    "chosen_subgoal_value_at_outcome_onset_time",
    "alt_goal_value_at_goal_onset_time",
    "alt_goal_value_at_action_onset_time",
    "alt_goal_value_at_outcome_onset_time",
    "alt_subgoal_value_at_goal_onset_time",
    "alt_subgoal_value_at_action_onset_time",
    "alt_subgoal_value_at_outcome_onset_time",
]

MODEL_COMPARISON_EVENTS = {
    "momentum": "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance",
    "prospective": "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_prospective",
    "progress": "composite_goal_subgoal_events_with_progress_at_goal_action_outcome_onset_with_switch_perseverance",
}


def default_fir_regressors_for_event(event_name):
    if event_name == MODEL_COMPARISON_EVENTS["progress"]:
        return [
            "chosen_goal_progress_at_goal_onset_time",
            "chosen_goal_progress_at_action_onset_time",
            "chosen_goal_progress_at_outcome_onset_time",
        ]
    if event_name in [
        MODEL_COMPARISON_EVENTS["momentum"],
        MODEL_COMPARISON_EVENTS["prospective"],
    ]:
        return [
            "chosen_goal_value_at_goal_onset_time",
            "chosen_goal_value_at_action_onset_time",
            "chosen_goal_value_at_outcome_onset_time",
        ]
    return list(DEFAULT_FIR_REGRESSORS)
DEFAULT_FIR_ROIS = [
    "central_vmpfc",
    "Fp1_l",
    "Fp1_r",
    "Fp2_l",
    "Fp2_r",
    "fp_switch_contrast",
    "acc_switch_contrast",
]
EPOCH_LABELS = {
    "goal": "Goal onset",
    "action": "Action onset",
    "outcome": "Outcome onset",
}


# Encode FIR settings in the output directory name to keep incompatible fits separate.
def fir_event_name(event_name, n_bins=10, duration_mode="tr", epoch_main_effects=False):
    suffix = "_epoch-main" if epoch_main_effects else ""
    return f"{event_name}_fir-{n_bins}_{duration_mode}{suffix}"


def fir_contrast_name(regressor, bin_idx):
    return f"{regressor}_bin{bin_idx:02d}"


def fir_column_name(regressor, bin_idx):
    return f"{regressor}_delay_{bin_idx}"


def infer_epoch(regressor):
    match = re.search(r"_at_(goal|action|outcome)_onset_time$", regressor)
    if match is None:
        return "unknown"
    return match.group(1)


def clean_regressor_list(regressors):
    if regressors is None:
        return list(DEFAULT_FIR_REGRESSORS)
    if isinstance(regressors, str):
        regressors = [r.strip() for r in regressors.split(",")]
    return [r for r in regressors if r]


def clean_roi_list(rois):
    if rois is None:
        return list(DEFAULT_FIR_ROIS)
    if isinstance(rois, str):
        rois = [r.strip() for r in rois.split(",")]
    return [r for r in rois if r]


# Resolve named masks and align them to the requested reference image.
def get_roi_mask(roi_name, reference_img=None, central_vmpfc_radius=5):
    roi_masks = ROIMasks()
    if roi_name == "central_vmpfc":
        roi_mask = roi_masks.get_roi_mask_from_mni_coords(
            roi_name, radius=central_vmpfc_radius
        )
    elif roi_name == "fp_switch_contrast":
        contrast_img = image.load_img(
            os.path.join(
                FMRI_OUTPUTS,
                "stay_switch_goal_vs_subgoal_composite",
                "group",
                "goal_switch_vs_stay-outcome",
                "group_contrast_map.nii.gz",
            )
        )
        roi_mask = roi_masks.get_peal_voxel_mask_from_contrast_img(
            contrast_img, atlas_label_name="Frontal Pole"
        )
    elif roi_name == "acc_switch_contrast":
        contrast_img = image.load_img(
            os.path.join(
                FMRI_OUTPUTS,
                "stay_switch_goal_vs_subgoal_composite",
                "group",
                "goal_switch_vs_stay-outcome",
                "group_contrast_map.nii.gz",
            )
        )
        roi_mask = roi_masks.get_peal_voxel_mask_from_contrast_img(
            contrast_img, atlas_label_name="Cingulate Gyrus, anterior division"
        )
    elif roi_name in ["Fp1_l", "Fp1_r", "Fp2_l", "Fp2_r"]:
        roi_mask = roi_masks.get_frontal_pole_roi(roi_name)
    elif roi_name == "vmpfc":
        roi_mask = roi_masks.get_vmpfc_whole_roi()
    else:
        roi_mask = roi_masks.get_roi_mask_from_atlas_label(roi_name, atlas_name="HO-c")

    if reference_img is not None:
        roi_mask = resample_mask_to_reference(roi_mask, reference_img)
    return roi_mask


def extract_roi_mean(img_path, roi_mask):
    img = image.load_img(img_path)
    masker = NiftiMasker(mask_img=roi_mask, standardize=False)
    values = masker.fit_transform(img)
    return {
        "mean_beta": float(np.mean(values)),
        "median_beta": float(np.median(values)),
        "n_voxels": int(values.shape[1]),
    }


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def write_csv(df, path):
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False)
    return path
