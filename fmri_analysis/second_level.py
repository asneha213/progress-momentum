# Group GLM stage: load participant contrast effects, fit an intercept-only group model, and
# save group maps plus residuals for cluster correction.
from first_level import FirstLevel
from event_recorder import get_contrast_name 
from cluster_correction import ClusterCorrection
from input_data import *
from roi_masks import get_mni_grey_matter_mask
import numpy as np

from nilearn.image import load_img
from nilearn import image
from nilearn.glm.second_level import SecondLevelModel
from nilearn.glm.second_level import make_second_level_design_matrix

import sys
import nibabel as nib
from nilearn.image import concat_imgs, new_img_like
import numpy as np


from event_recorder import EventRecorder


class SecondLevel:
    def __init__(self, event, contrast, smoothing=5):
        self.event = event
        self.contrast = contrast
        self.smoothing = smoothing

    # Composite models supply run--1 effect maps; independent-run models supply
    # fixed_fx_contrast maps.
    def collate_contrasts_subjects(self, subject_ids=None, collate_runs=False, composite=False):
        if not subject_ids:
            subject_ids = ACTIVE_PREPROCESSED
        contrast_imgs = []
        if collate_runs:
            for subject_id in subject_ids:
                FirstLevel().compute_contrast(subject_id, self.event, self.contrast, composite=composite)
                FirstLevel().collate_contrast_maps_across_runs(subject_id, self.event, self.contrast, composite=composite)

        for subject_id in subject_ids:
            sub_str, run_str = run_string(subject_id, 1)
            contrast_name = get_contrast_name(self.contrast)
            output_dir = FMRI_OUTPUTS + self.event + "/" + sub_str + "/" + contrast_name + "/"
            if composite:
                sub_str, run_str = run_string(subject_id, -1)
                effect_size_filename = output_dir + run_str + '_fwhm-' + str(self.smoothing) + '_effect_size.nii.gz'
            else:
                effect_size_filename = output_dir + 'fixed_fx_contrast.nii.gz'
            effect_size_img = load_img(effect_size_filename)
            contrast_imgs.append(effect_size_img)

        return contrast_imgs

    def save_contrast_mask_to_file(self, contrast_name, cluster_correction=True, residuals_file=None, dof=None, mask_img=None):
        outdir = FMRI_OUTPUTS + self.event + '/group/' + contrast_name + '/'
        
        if cluster_correction:
            ClusterCorrection(self.event, contrast_name, group=True).cluster_correct_zmap(
                residuals_file=residuals_file, dof=dof, mask_img=mask_img
            )
        

        cluster_corrected_file = outdir + "group_z_map_cluster_corrected.nii.gz"
        if not os.path.exists(cluster_corrected_file):
            print(f"Warning: Cluster-corrected file not found: {cluster_corrected_file}")
            print("Skipping mask creation. Cluster correction may have failed.")
            return
        
        z_map = image.load_img(cluster_corrected_file)
        thresholded_img = image.threshold_img(z_map, threshold=3.1)
        mask = image.math_img('img > 0', img=thresholded_img)
        mask.to_filename(outdir + 'group_z_map_cluster_corrected_mask.nii')


    # Fit a group mean across participant effects and retain residuals needed for spatial
    # inference.
    def run_second_level_analysis(self, subject_ids=None, collate_runs=False, composite=False):
        contrast_imgs = self.collate_contrasts_subjects(subject_ids, collate_runs, composite=composite)
        design_matrix = make_second_level_design_matrix(np.arange(len(contrast_imgs)))
        

        grey_matter_mask = get_mni_grey_matter_mask()

        grey_matter_mask = image.resample_to_img(grey_matter_mask, contrast_imgs[0], interpolation='nearest')


        # The grey-matter mask prepared above is passed to cluster correction; this GLM fit
        # itself uses mask_img=None.
        second_level_model = SecondLevelModel(smoothing_fwhm=self.smoothing, mask_img=None).fit(contrast_imgs, design_matrix=design_matrix)
        z_map = second_level_model.compute_contrast(output_type='z_score')
        effect_size = second_level_model.compute_contrast(output_type='effect_size')
        effect_variance = second_level_model.compute_contrast(output_type='effect_variance')


        residual_list = []
        for contrast_img in contrast_imgs:
            residual_subject = image.math_img('img1 - img2', img1=contrast_img, img2=effect_size)
            residual_list.append(residual_subject)
        

        residuals_img = concat_imgs(residual_list)

        contrast_name = get_contrast_name(self.contrast)
        outdir = FMRI_OUTPUTS + self.event + '/group/' + contrast_name + '/'
        if not os.path.exists(outdir):
            os.makedirs(outdir)
        z_map.to_filename(outdir + 'group_contrast_map.nii.gz')
        effect_size.to_filename(outdir + 'group_contrast_map_effect_size.nii.gz')
        effect_variance.to_filename(outdir + 'group_contrast_map_effect_variance.nii.gz')
        residuals_file = outdir + 'group_level_residuals.nii.gz'
        residuals_img.to_filename(residuals_file)
        

        n_subjects = len(contrast_imgs)
        dof = n_subjects - 1
        

        self.save_contrast_mask_to_file(contrast_name, cluster_correction=True, 
                                        residuals_file=residuals_file, dof=dof, mask_img=grey_matter_mask)

        return second_level_model, z_map


if __name__ == '__main__':

    event = sys.argv[1]
    contrast_id = sys.argv[2]

    ppi = sys.argv[3] if len(sys.argv) > 3 else 'false'
    if ppi == 'true':


        contrasts = [
            (['ppi_goal_stay', 'ppi_goal_switch'], [1, -1], 'ppi_stay_vs_switch_goal'),
            (['ppi_subgoal_stay', 'ppi_subgoal_switch'], [1, -1], 'ppi_stay_vs_switch_subgoal'),
            (['ppi_goal_switch', 'ppi_subgoal_switch'], [1, -1], 'ppi_switch_goal_vs_subgoal')
        ]
    else:

        event_recorder = EventRecorder(10)
        contrasts = event_recorder.get_event_contrasts(event)


    contrast = contrasts[int(contrast_id)]
    SecondLevel(event, contrast).run_second_level_analysis(collate_runs=True, composite=True)

    contrast_name = get_contrast_name(contrast)
    residuals_file = FMRI_OUTPUTS + event + '/group/' + contrast_name + '/' + 'group_level_residuals.nii.gz'
    dof = 29 - 1
    

    grey_matter_mask = get_mni_grey_matter_mask()

    contrast_imgs = SecondLevel(event, contrast).collate_contrasts_subjects(collate_runs=False, composite=True)
    if contrast_imgs:
        grey_matter_mask = image.resample_to_img(grey_matter_mask, contrast_imgs[0], interpolation='nearest')
    
    SecondLevel(event, contrast).save_contrast_mask_to_file(contrast_name, cluster_correction=True, 
                                    residuals_file=residuals_file, dof=dof, mask_img=grey_matter_mask)