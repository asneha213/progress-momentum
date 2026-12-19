# Table 2 imaging cache stage: summarize each participant fixed-effect contrast in an ROI and
# save beta values together with their participant IDs.
import os
import re
import sys

import numpy as np
from nibabel.affines import apply_affine
from nilearn import datasets, image
from nilearn.maskers import NiftiMasker

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../analysis/src")

from fmri_datautils import ACTIVE_PREPROCESSED, FMRI_OUTPUTS
from input_data import run_string
from roi_masks import ROIMasks, resample_mask_to_reference
from fmri_datautils import CACHE_DIR


STRIATUM_HOS_LABELS = [
    "Left Caudate",
    "Right Caudate",
    "Left Putamen",
    "Right Putamen",
    "Left Accumbens",
    "Right Accumbens",
]

FRONTAL_POLE_ROI_MASKS = ["Fp1_l", "Fp1_r", "Fp2_l", "Fp2_r"]


def get_contrast_img_from_event(event_name, contrast_name):
    """Load a group-level contrast image used to define peak-voxel masks."""
    contrast_path = os.path.join(
        FMRI_OUTPUTS,
        event_name,
        "group",
        contrast_name,
        "group_contrast_map.nii.gz",
    )
    return image.load_img(contrast_path)


def get_striatum_peak_mask_from_contrast_img(contrast_img, radius=3):
    """Use all HO-subcortical striatal labels and return a sphere around the peak."""
    atlas = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    atlas_img = image.load_img(atlas.maps)
    striatum_label_indices = [atlas.labels.index(label) for label in STRIATUM_HOS_LABELS]
    striatum_data = np.isin(atlas_img.get_fdata(), striatum_label_indices).astype(np.uint8)
    striatum_img = image.new_img_like(atlas_img, striatum_data)
    striatum_mask = resample_mask_to_reference(striatum_img, contrast_img)

    mask_data = striatum_mask.get_fdata().astype(bool)
    contrast_data = contrast_img.get_fdata()
    if contrast_data.ndim == 4:
        contrast_data = contrast_data[..., 0]

    if not np.any(mask_data):
        raise ValueError("No striatum voxels found after resampling HO-s mask to contrast image.")

    striatum_values = contrast_data[mask_data]
    peak_relative_idx = int(np.argmax(striatum_values))
    peak_ijk = tuple(map(int, np.column_stack(np.where(mask_data))[peak_relative_idx]))
    peak_xyz = tuple(map(float, apply_affine(contrast_img.affine, peak_ijk)))
    print(f"Striatum peak value: {float(contrast_data[peak_ijk])}")
    print(f"Striatum peak xyz: {peak_xyz}")

    return ROIMasks().get_roi_mask_from_mni_coords(
        "striatum_peak",
        radius=radius,
        mni_coords=[peak_xyz],
    )


FIXED_ROI_DEFINING_CONTRASTS = {
    "vmpfc_switch_contrast_switch": {
        "event_name": "stay_switch_goal_vs_subgoal_composite",
        "contrast_name": "goal_switch_vs_stay-outcome",
        "atlas_label_name": "vmpfc",
        "atlas_name": "vmpfc",
    },
    "vmpfc_switch_contrast_value": {
        "event_name": "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance",
        "contrast_name": "chosen_goal_value_at_outcome_onset_time",
        "atlas_label_name": "vmpfc",
        "atlas_name": "vmpfc",
    },
    "fp_switch_contrast_switch": {
        "event_name": "stay_switch_goal_vs_subgoal_composite",
        "contrast_name": "goal_switch_vs_stay-outcome",
        "atlas_label_name": "Frontal Pole",
    },
    "fp_switch_contrast_value": {
        "event_name": "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance",
        "contrast_name": "alt_goal_value_at_outcome_onset_time",
        "atlas_label_name": "Frontal Pole",
    },
    "pcc_switch_contrast_switch": {
        "event_name": "stay_switch_goal_vs_subgoal_composite",
        "contrast_name": "subgoal_switch_vs_stay-goal",
        "atlas_label_name": "Cingulate Gyrus, posterior division",
    },
    "insula_switch_contrast_switch": {
        "event_name": "stay_switch_goal_vs_subgoal_composite",
        "contrast_name": "goal_switch_vs_stay-outcome",
        "atlas_label_name": "Insular Cortex",
    },
    "acc_switch_contrast_switch": {
        "event_name": "stay_switch_goal_vs_subgoal_composite",
        "contrast_name": "goal_switch_vs_stay-outcome",
        "atlas_label_name": "Cingulate Gyrus, anterior division",
    },
    "precuneus_switch_contrast_switch": {
        "event_name": "stay_switch_goal_vs_subgoal_composite",
        "contrast_name": "goal_switch_vs_stay-outcome",
        "atlas_label_name": "Precuneous Cortex",
    },
    "striatum_switch_contrast_value": {
        "event_name": "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance",
        "contrast_name": "chosen_goal_value_at_outcome_onset_time",
        "roi_type": "striatum_peak",
    },
    "straitum_switch_contrast_value": {
        "event_name": "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance",
        "contrast_name": "chosen_goal_value_at_outcome_onset_time",
        "roi_type": "striatum_peak",
    },
}


def get_roi_mask(roi_mask_name, event_name=None, contrast_name=None):
    """Resolve ROI mask names using the conventions in individual_differences.py."""
    roi_masks = ROIMasks()

    if roi_mask_name == "vmpfc":
        return roi_masks.get_vmpfc_whole_roi()
    if roi_mask_name == "central_vmpfc":
        return roi_masks.get_roi_mask_from_mni_coords(roi_mask_name, radius=3)
    if roi_mask_name in FIXED_ROI_DEFINING_CONTRASTS:
        roi_source = FIXED_ROI_DEFINING_CONTRASTS[roi_mask_name]
        contrast_img = get_contrast_img_from_event(
            roi_source["event_name"],
            roi_source["contrast_name"],
        )
        if roi_source.get("roi_type") == "striatum_peak":
            return get_striatum_peak_mask_from_contrast_img(contrast_img)

        roi_kwargs = {"atlas_label_name": roi_source["atlas_label_name"]}
        if "atlas_name" in roi_source:
            roi_kwargs["atlas_name"] = roi_source["atlas_name"]
        return roi_masks.get_peal_voxel_mask_from_contrast_img(
            contrast_img,
            **roi_kwargs,
        )
    if roi_mask_name.endswith("switch_contrast"):
        raise ValueError(
            f"Ambiguous switch-contrast ROI mask: {roi_mask_name}. "
            "Use an explicit fixed ROI name such as fp_switch_contrast_switch, "
            "fp_switch_contrast_value, vmpfc_switch_contrast_switch, or "
            "vmpfc_switch_contrast_value."
        )
    if roi_mask_name in FRONTAL_POLE_ROI_MASKS:
        return roi_masks.get_frontal_pole_roi(roi_mask_name)
    if roi_mask_name in [
        "Ndentd_l",
        "Ndentd_r",
        "Ndentv_l",
        "Ndentv_r",
        "Nfast_l",
        "Nfast_r",
        "Nfastv_l",
        "Ninterp_l",
        "Ninterp_r",
    ]:
        return roi_masks.get_cerebellum_roi(roi_mask_name)

    return roi_masks.get_roi_mask_from_atlas_label(roi_mask_name, atlas_name="HO-c")


def _safe_cache_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _load_roi_mask(roi_mask, event_name=None, contrast_name=None):
    if isinstance(roi_mask, str) and os.path.exists(roi_mask):
        return image.load_img(roi_mask), os.path.basename(roi_mask).replace(".nii.gz", "").replace(".nii", "")
    if isinstance(roi_mask, str) and (roi_mask.endswith((".nii", ".nii.gz")) or os.sep in roi_mask):
        raise FileNotFoundError(f"ROI mask file not found: {roi_mask}")
    if isinstance(roi_mask, str):
        return get_roi_mask(roi_mask, event_name=event_name, contrast_name=contrast_name), roi_mask
    return image.load_img(roi_mask), "roi_mask"


def get_fixed_fx_contrast_path(subject_id, event_name, contrast_name):
    sub_str, _ = run_string(subject_id, 1)
    return os.path.join(
        FMRI_OUTPUTS,
        event_name,
        sub_str,
        contrast_name,
        "fixed_fx_contrast.nii.gz",
    )


# Store participant IDs alongside betas; vector position alone is insufficient for joining
# behavioral caches.
def get_individual_contrast_betas(
    event_name,
    contrast_name,
    roi_mask,
    subject_ids=None,
    cache_dir=CACHE_DIR,
    save=True,
):
    """
    Return one mean fixed-effect contrast beta per subject and optionally cache it.

    Parameters
    ----------
    event_name : str
        First-level output directory under FMRI_OUTPUTS.
    contrast_name : str
        Contrast/regressor directory under each subject's event directory.
    roi_mask : str or Niimg-like
        ROI mask name recognized by get_roi_mask(), or an already-loaded mask image.
    subject_ids : iterable[int] or None
        Subjects to process. Defaults to ACTIVE_PREPROCESSED.
    cache_dir : str
        Base cache directory.
    save : bool
        If True, save beta_values.npy and subject_ids.npy in the contrast cache folder.

    Returns
    -------
    beta_values : np.ndarray
        Mean ROI beta for each successfully processed subject.
    subject_ids : np.ndarray
        Subject ids corresponding to beta_values.
    output_dir : str
        Cache directory for this event/contrast/ROI combination.
    """
    if subject_ids is None:
        subject_ids = ACTIVE_PREPROCESSED

    mask_img, roi_mask_name = _load_roi_mask(
        roi_mask,
        event_name=event_name,
        contrast_name=contrast_name,
    )

    output_dir = os.path.join(
        cache_dir,
        f"{_safe_cache_name(event_name)}_{_safe_cache_name(contrast_name)}_{_safe_cache_name(roi_mask_name)}",
    )

    beta_values = []
    processed_subject_ids = []
    for subject_id in subject_ids:
        contrast_path = get_fixed_fx_contrast_path(subject_id, event_name, contrast_name)
        if not os.path.exists(contrast_path):
            print(f"Skipping subject {subject_id}: missing {contrast_path}")
            continue

        contrast_img = image.load_img(contrast_path)
        mask_resampled = resample_mask_to_reference(mask_img, contrast_img)
        masker = NiftiMasker(mask_img=mask_resampled, standardize=False)
        roi_values = masker.fit_transform(contrast_img)

        beta_values.append(float(np.mean(roi_values)))
        processed_subject_ids.append(subject_id)

    beta_values = np.asarray(beta_values, dtype=float)
    processed_subject_ids = np.asarray(processed_subject_ids, dtype=int)

    if save:
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, "beta_values.npy"), beta_values)
        np.save(os.path.join(output_dir, "subject_ids.npy"), processed_subject_ids)

    return beta_values, processed_subject_ids, output_dir


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: python get_individual_contrast_correlations.py "
            "<event_name> <contrast_name> <roi_mask_name>"
        )

    betas, subjects, outdir = get_individual_contrast_betas(
        event_name=sys.argv[1],
        contrast_name=sys.argv[2],
        roi_mask=sys.argv[3],
    )
    print(f"Saved {len(betas)} subject beta values for {len(subjects)} subjects to {outdir}")
