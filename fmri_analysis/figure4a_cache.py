# Historical Figure 4A input cache: ROI-average BOLD is standardized within each run. These
# caches use a different preprocessing contract from Table 1 cross-validation.
"""Historical Figure 4A ROI caches, independent of Table 1 prediction code.

Average the preprocessed BOLD voxels in the ROI, then z-score within run.
No additional motion regression, drift filtering, smoothing, or censoring.
Existing historical sub-*.npz caches are read without being overwritten.
"""
from pathlib import Path

import numpy as np


def zscore_within_run(values):
    values = np.asarray(values, dtype=float)
    mean = np.nanmean(values)
    sd = np.nanstd(values, ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return values - mean
    return (values - mean) / sd


def extract_vmpfc_mean(subject_id, run, space, roi_name, roi_radius):
    from input_data import InputSubject
    from fir_utils import get_roi_mask
    from nilearn.maskers import NiftiMasker

    img = InputSubject(subject_id).bold_img(run, space=space)
    roi_mask = get_roi_mask(
        roi_name, reference_img=img, central_vmpfc_radius=roi_radius
    )
    values = NiftiMasker(mask_img=roi_mask, standardize=False).fit_transform(img)
    if values.shape[1] == 0:
        raise ValueError(f"{roi_name} ROI has zero voxels for subject {subject_id}, run {run}")
    return zscore_within_run(np.mean(values, axis=1)), int(values.shape[1])


class Figure4ARunCache:
    def __init__(self, space, roi_name, roi_radius, cache_dir=None):
        self.space = space
        self.roi_name = roi_name
        self.roi_radius = roi_radius
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def cache_path(self, subject_id, run):
        if self.cache_dir is None:
            return None
        radius = f"{float(self.roi_radius):g}"
        return self.cache_dir / (
            f"sub-{subject_id:03d}_run-{run}_{self.space}_{self.roi_name}_radius-{radius}.npz"
        )

    # Reuse the existing run cache when available; otherwise extract and store the historical
    # ROI signal.
    def get(self, subject_id, run):
        key = (subject_id, run, self.space, self.roi_name, self.roi_radius)
        if key not in self._cache:
            path = self.cache_path(subject_id, run)
            if path is not None and path.exists():
                with np.load(path) as cached:
                    self._cache[key] = (cached["y"].copy(), int(cached["n_voxels"]))
            else:
                y, n_voxels = extract_vmpfc_mean(
                    subject_id, run, self.space, self.roi_name, self.roi_radius
                )
                self._cache[key] = (y, n_voxels)
                if path is not None:
                    np.savez_compressed(path, y=y, n_voxels=n_voxels)
        return self._cache[key]
