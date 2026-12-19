# FIR group stage: combine participant maps separately for every regressor/bin, then export
# subject ROI betas and group summaries consumed by plot_fir.py.
import argparse
import os
import sys

import numpy as np
import pandas as pd
from nilearn import image
from nilearn.glm.second_level import SecondLevelModel, make_second_level_design_matrix
from nilearn.image import concat_imgs, load_img

from fir_utils import (
    DEFAULT_FIR_EVENT,
    DEFAULT_FIR_ROIS,
    clean_regressor_list,
    clean_roi_list,
    default_fir_regressors_for_event,
    ensure_dir,
    extract_roi_mean,
    fir_contrast_name,
    fir_event_name,
    get_roi_mask,
    infer_epoch,
    write_csv,
)
from fmri_datautils import ACTIVE_PREPROCESSED, FMRI_OUTPUTS
from input_data import run_string


class SecondLevelFIR:
    def __init__(
        self,
        event=DEFAULT_FIR_EVENT,
        n_bins=10,
        smoothing=5,
        duration_mode="tr",
        central_vmpfc_radius=5,
        epoch_main_effects=True,
    ):
        self.event = event
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.duration_mode = duration_mode
        self.central_vmpfc_radius = central_vmpfc_radius
        self.epoch_main_effects = epoch_main_effects
        self.fir_event = fir_event_name(
            event, n_bins, duration_mode, epoch_main_effects=epoch_main_effects
        )

    @property
    def root(self):
        return os.path.join(FMRI_OUTPUTS, self.fir_event)

    def subject_effect_path(self, subject_id, regressor, bin_idx):
        sub_str, run_str = run_string(subject_id, -1)
        contrast_name = fir_contrast_name(regressor, bin_idx)
        return os.path.join(
            self.root,
            sub_str,
            contrast_name,
            f"{run_str}_fwhm-{self.smoothing}_effect_size.nii.gz",
        )

    def group_dir(self, regressor, bin_idx):
        return ensure_dir(
            os.path.join(self.root, "group", fir_contrast_name(regressor, bin_idx))
        )

    # Track the actual available participant set for each bin rather than assuming all maps
    # exist.
    def _available_subject_imgs(self, subject_ids, regressor, bin_idx):
        rows = []
        imgs = []
        for subject_id in subject_ids:
            img_path = self.subject_effect_path(subject_id, regressor, bin_idx)
            if os.path.exists(img_path):
                imgs.append(load_img(img_path))
                rows.append(
                    {
                        "subject_id": subject_id,
                        "regressor": regressor,
                        "epoch": infer_epoch(regressor),
                        "bin": bin_idx,
                        "time_s": bin_idx * 1.12,
                        "effect_size_path": img_path,
                    }
                )
            else:
                print(f"Missing subject map: {img_path}")
        return imgs, rows

    def run_group_bin(self, subject_ids, regressor, bin_idx):
        contrast_imgs, rows = self._available_subject_imgs(subject_ids, regressor, bin_idx)
        if len(contrast_imgs) < 2:
            print(
                f"Skipping {regressor} bin {bin_idx}: need >=2 maps, found {len(contrast_imgs)}."
            )
            return None

        design_matrix = make_second_level_design_matrix(np.arange(len(contrast_imgs)))
        second_level_model = SecondLevelModel(smoothing_fwhm=self.smoothing, mask_img=None)
        second_level_model = second_level_model.fit(
            contrast_imgs, design_matrix=design_matrix
        )
        z_map = second_level_model.compute_contrast(output_type="z_score")
        effect_size = second_level_model.compute_contrast(output_type="effect_size")
        effect_variance = second_level_model.compute_contrast(
            output_type="effect_variance"
        )

        residual_list = [
            image.math_img("img1 - img2", img1=contrast_img, img2=effect_size)
            for contrast_img in contrast_imgs
        ]
        residuals_img = concat_imgs(residual_list)

        outdir = self.group_dir(regressor, bin_idx)
        z_map.to_filename(os.path.join(outdir, "group_z_score.nii.gz"))
        z_map.to_filename(os.path.join(outdir, "group_contrast_map.nii.gz"))
        effect_size.to_filename(os.path.join(outdir, "group_effect_size.nii.gz"))
        effect_size.to_filename(
            os.path.join(outdir, "group_contrast_map_effect_size.nii.gz")
        )
        effect_variance.to_filename(os.path.join(outdir, "group_effect_variance.nii.gz"))
        effect_variance.to_filename(
            os.path.join(outdir, "group_contrast_map_effect_variance.nii.gz")
        )
        residuals_img.to_filename(os.path.join(outdir, "group_level_residuals.nii.gz"))

        return rows

    # Extract participant effects first so group uncertainty reflects between-participant
    # variation.
    def extract_roi_table(self, subject_rows, rois):
        if not subject_rows:
            return pd.DataFrame()

        reference_img = load_img(subject_rows[0]["effect_size_path"])
        roi_masks = {
            roi: get_roi_mask(
                roi,
                reference_img=reference_img,
                central_vmpfc_radius=self.central_vmpfc_radius,
            )
            for roi in rois
        }

        roi_rows = []
        for row in subject_rows:
            for roi, roi_mask in roi_masks.items():
                stats = extract_roi_mean(row["effect_size_path"], roi_mask)
                roi_rows.append({**row, "roi": roi, **stats})
        return pd.DataFrame(roi_rows)

    def run(self, subject_ids=None, regressors=None, rois=None):
        subject_ids = subject_ids or ACTIVE_PREPROCESSED
        regressors = (
            default_fir_regressors_for_event(self.event)
            if regressors is None
            else clean_regressor_list(regressors)
        )
        rois = clean_roi_list(rois)

        all_subject_rows = []
        for regressor in regressors:
            for bin_idx in range(self.n_bins):
                rows = self.run_group_bin(subject_ids, regressor, bin_idx)
                if rows:
                    all_subject_rows.extend(rows)

        subject_maps_df = pd.DataFrame(all_subject_rows)
        subject_maps_path = self.write_merged_csv(
            subject_maps_df,
            os.path.join(self.root, "group", "fir_subject_maps.csv"),
            merge_keys=["regressor", "bin", "subject_id"],
        )

        roi_df = self.extract_roi_table(all_subject_rows, rois)
        roi_path = self.write_merged_csv(
            roi_df,
            os.path.join(self.root, "group", "fir_roi_subject_betas.csv"),
            merge_keys=["regressor", "bin", "subject_id", "roi"],
        )

        if not roi_df.empty:
            summary = (
                roi_df.groupby(["regressor", "epoch", "bin", "time_s", "roi"], as_index=False)
                .agg(
                    mean_beta=("mean_beta", "mean"),
                    sem_beta=("mean_beta", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                    n_subjects=("subject_id", "nunique"),
                    n_voxels=("n_voxels", "median"),
                )
            )
            summary_path = self.write_merged_csv(
                summary,
                os.path.join(self.root, "group", "fir_roi_summary.csv"),
                merge_keys=["regressor", "bin", "roi"],
            )
        else:
            summary_path = None

        print(f"Subject maps CSV: {subject_maps_path}")
        print(f"ROI subject betas CSV: {roi_path}")
        if summary_path:
            print(f"ROI summary CSV: {summary_path}")
        return subject_maps_df, roi_df

    # Replace matching keys when rerunning a subset and keep results for untouched
    # bins/regressors.
    def write_merged_csv(self, new_df, path, merge_keys):
        if new_df.empty:
            return write_csv(new_df, path)
        if os.path.exists(path):
            old_df = pd.read_csv(path)
            if not old_df.empty and all(key in old_df.columns for key in merge_keys):
                new_keys = new_df[merge_keys].drop_duplicates()
                old_df = old_df.merge(
                    new_keys.assign(_replace=True),
                    on=merge_keys,
                    how="left",
                )
                old_df = old_df[old_df["_replace"].isna()].drop(columns=["_replace"])
                new_df = pd.concat([old_df, new_df], ignore_index=True, sort=False)
        return write_csv(new_df, path)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Run second-level FIR group maps and ROI extraction."
    )
    parser.add_argument("--event", default=DEFAULT_FIR_EVENT)
    parser.add_argument("--regressors", nargs="*", default=None)
    parser.add_argument("--rois", nargs="*", default=DEFAULT_FIR_ROIS)
    parser.add_argument("--subjects", nargs="*", type=int, default=None)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--smoothing", type=int, default=5)
    parser.add_argument(
        "--duration-mode", choices=["tr", "stick", "original"], default="tr"
    )
    parser.add_argument(
        "--no-epoch-main-effects",
        action="store_true",
        help="Read from the older FIR folder without unmodulated epoch main effects.",
    )
    parser.add_argument("--central-vmpfc-radius", type=float, default=5)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    SecondLevelFIR(
        event=args.event,
        n_bins=args.n_bins,
        smoothing=args.smoothing,
        duration_mode=args.duration_mode,
        central_vmpfc_radius=args.central_vmpfc_radius,
        epoch_main_effects=not args.no_epoch_main_effects,
    ).run(
        subject_ids=args.subjects,
        regressors=args.regressors,
        rois=args.rois,
    )
