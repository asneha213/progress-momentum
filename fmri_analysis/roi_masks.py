# ROI construction from atlas labels, coordinates, or contrast peaks. Resampling aligns mask
# voxels with the image being summarized; ROI definitions remain analysis-specific.
from nilearn.input_data import NiftiLabelsMasker, NiftiSpheresMasker

from nilearn.image import math_img, binarize_img
from nilearn import image
from nilearn import datasets, image

import nibabel as nib

from input_data import *
from fmri_datautils import *
import numpy as np
import scipy
import scipy.ndimage
from nibabel.affines import apply_affine


def get_mni_grey_matter_mask():
    from nilearn.plotting import plot_stat_map


    tissue_maps = datasets.fetch_icbm152_2009()


    gm_prob_map = tissue_maps.gm


    gm_mask = image.math_img("img > 0.2", img=gm_prob_map)

    return gm_mask


def resample_mask_to_reference(mask_img, reference_img):
    """
    Resample a mask image to match the dimensions and affine of a reference image.
    """
    resampled_mask = image.resample_to_img(mask_img, reference_img, interpolation='nearest')
    return resampled_mask

    
class ROIMasks:
    def __init__(self):
        pass


    def get_mni_coords_of_rois_of_interest(self):
        rois = {
            'central_vmpfc': [(-2, 40, -4)],
            'ventral_vmpfc': [(-2, 28, -18)],
            'anterior_vmpfc': [(-4, 58, -8)],
            'left_right_contrast': [(-54, -20, 52)],
        }
        return rois


    def get_roi_mask_from_mni_coords(self, roi_label, radius, mni_coords=None):
        if mni_coords is None:
            coords = self.get_mni_coords_of_rois_of_interest()[roi_label]
        else:
            coords = mni_coords

        mni_template = datasets.load_mni152_template()
        brain_mask = datasets.load_mni152_brain_mask()

        masker = NiftiSpheresMasker(seeds=coords, radius=radius, mask_img=brain_mask, standardize=False, detrend=False)

        roi_mask = masker.fit_transform(mni_template)


        roi_img = masker.inverse_transform(roi_mask)

        roi_outdir = FMRI_OUTPUTS + 'roi_masks/'
        if not os.path.exists(roi_outdir):
            os.makedirs(roi_outdir)

        roi_img.to_filename(roi_outdir + f"{roi_label}_mask.nii.gz")

        return roi_img


    def get_frontal_pole_roi(self, name):
        frontal_pole_roi_path = ATLAS_DIR + 'frontalpole/Area-' + name + 'h_MNI152.nii.gz'
        fp_prob = image.load_img(frontal_pole_roi_path)
        thr = 0.25
        fp_thr = image.threshold_img(fp_prob, threshold=thr)

        fp_bin = image.math_img("img > 0", img=fp_thr)
        roi_img = image.load_img(fp_bin)
        return roi_img

    def get_cerebellum_roi(self, name):
        cerebellum_roi_path = ATLAS_DIR + 'cerebellum/Cerebellum-' + name + 'h_MNI152.nii.gz'
        fp_prob = image.load_img(cerebellum_roi_path)
        thr = 0.25
        fp_thr = image.threshold_img(fp_prob, threshold=thr)

        fp_bin = image.math_img("img > 0", img=fp_thr)
        roi_img = image.load_img(fp_bin)
        return roi_img

    def get_vmpfc_whole_roi(self):
        vmpfc_roi_path = ATLAS_DIR + 'searchlight/VMPFC-mask-final.nii.gz'
        roi_img = image.load_img(vmpfc_roi_path)
        return roi_img


    def get_atlas(self, atlas_name):
        if atlas_name == 'AAL':
            self.atlas = datasets.fetch_atlas_aal()
        elif atlas_name == 'HO-c':
            self.atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
        elif atlas_name == 'HO-s':
            self.atlas = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')
        elif atlas_name == 'Juelich':
            self.atlas = datasets.fetch_atlas_juelich('maxprob-thr25-2mm')
        elif atlas_name == 'MNI':
            self.atlas = datasets.fetch_icbm152_2009()
        else:
            raise ValueError("Atlas not found")

        self.atlas_filename = self.atlas.filename
        self.atlas_labels = self.atlas.labels

        return self.atlas

    def get_roi_mask_from_atlas_label(self, label_name, atlas_name='HO-c'):
        self.get_atlas(atlas_name)
        atlas_img = self.atlas.maps
        labels = self.atlas.labels
        label_index = labels.index(label_name)
        mask = math_img("img == %d" % label_index, img=atlas_img)
        binarize_mask = binarize_img(mask, threshold=0, two_sided=False)
        return binarize_mask


    def get_peal_voxel_mask_from_contrast_img(
        self,
        contrast_img,
        atlas_label_name,
        connected_comp_idx=1,
        atlas_name='HO-c',
        use_abs_peak=False,
        radius=3,
    ):
        """
        Get the atlas mask from a contrast image AND the peak voxel within the selected connected component.

        Returns
        -------
        component_mask : Nifti1Image
            Binary mask (uint8) of the selected connected component.
        peak_ijk : tuple[int, int, int]
            Peak voxel index (i, j, k) in voxel space.
        peak_xyz : tuple[float, float, float]
            Peak coordinate in world space (e.g., MNI) using contrast_img.affine.
        peak_val : float
            Contrast value at the peak voxel (signed, even if use_abs_peak=True).
        """

        if atlas_name == 'cerebellum':
            mask = ATLAS_DIR + 'Buckner_2011/rois_7/roi_' + atlas_label_name + '.nii.gz'
        elif atlas_name == 'vmpfc':
            mask = ATLAS_DIR + 'searchlight/VMPFC-mask-final.nii.gz'
        else:
            mask = self.get_roi_mask_from_atlas_label(atlas_label_name, atlas_name)
        resampled_mask = resample_mask_to_reference(mask, contrast_img)


        mask_data = image.get_data(resampled_mask)
        labeled_array, num_features = scipy.ndimage.label(mask_data)


        component_data = (labeled_array == connected_comp_idx).astype(np.uint8)
        component_mask = image.new_img_like(resampled_mask, component_data)


        contrast_data = image.get_data(contrast_img)


        in_comp = component_data.astype(bool)
        if not np.any(in_comp):
            raise ValueError(
                f"No voxels found for connected_comp_idx={connected_comp_idx} "
                f"(num_features={num_features})."
            )

        comp_vals = contrast_data[in_comp]

        if use_abs_peak:

            rel_idx = np.argmax(np.abs(comp_vals))
        else:

            rel_idx = np.argmax(comp_vals)


        comp_voxels = np.column_stack(np.where(in_comp))
        peak_ijk = tuple(map(int, comp_voxels[rel_idx]))

        peak_val = float(contrast_data[peak_ijk])
        print(f"Peak value: {peak_val}")


        peak_xyz = tuple(map(float, apply_affine(contrast_img.affine, peak_ijk)))

        print(f"Peak xyz: {peak_xyz}")


        peak_voxel_mask = self.get_roi_mask_from_mni_coords(
            atlas_label_name, radius=radius, mni_coords=[peak_xyz]
        )


        return peak_voxel_mask

        
class RegionMasker:
    
    def __init__(self, reference_img, atlas_name='HO-c'):
       
        self.atlas_name = atlas_name
        self.get_atlas(atlas_name)
        self.resampled_atlas_img = self.resample_atlas_img(reference_img)

    def get_atlas(self):
        if self.atlas_name == 'AAL':
            self.atlas = datasets.fetch_atlas_aal()
        elif self.atlas_name == 'HO-c':
            self.atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
        elif self.atlas_name == 'HO-s':
            self.atlas = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')
        elif self.atlas_name == 'Juelich':
            self.atlas = datasets.fetch_atlas_juelich('maxprob-thr25-2mm')
        elif self.atlas_name == 'MNI':
            self.atlas = datasets.fetch_icbm152_2009()
        else:
            raise ValueError("Atlas not found")

        self.atlas_filename = self.atlas.filename
        self.atlas_labels = self.atlas.labels
        return NiftiLabelsMasker(labels_img=self.atlas.maps, standardize=True)


    def resample_atlas_img(self, reference_img):
        resampled_atlas_img = image.resample_to_img(self.atlas_filename,
                                                    reference_img,
                                                    interpolation='nearest')
        return resampled_atlas_img


