# Trialwise GLM estimation: LSA uses separate trial regressors in one design; LSS isolates a
# target trial for each fit. Saved beta maps feed the vmPFC extraction stage.


from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import index_img, concat_imgs, load_img

from design_matrices import DesignMatrices
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'events'))
from event_recorder import EventRecorder
from input_data import *

import numpy as np
import joblib

import sys


def lss_transformer(df, row_number):
    """Label one trial for one LSS model.

    Parameters
    ----------
    df : pandas.DataFrame
        BIDS-compliant events file information.
    row_number : int
        Row number in the DataFrame.
        This indexes the trial that will be isolated.

    Returns
    -------
    df : pandas.DataFrame
        Update events information, with the select trial's trial type isolated.
    trial_name : str
        Name of the isolated trial's trial type.
    """
    df = df.copy()


    trial_condition = df.loc[row_number, "trial_type"]
    trial_type_series = df["trial_type"]
    trial_type_series = trial_type_series.loc[
        trial_type_series == trial_condition
    ]
    trial_type_list = trial_type_series.index.tolist()
    trial_number = trial_type_list.index(row_number)


    trial_name = f"{trial_condition}__{trial_number:03d}"
    df.loc[row_number, "trial_type"] = trial_name
    return df, trial_name


class BetaSeriesModeling:
    def __init__(self, smoothing=None, space="MNI"):
        self.tr = 1.12
        self.smoothing = smoothing
        self.space = space


    def get_lsa_beta_series_maps(self, subject_id, run, event, column_name="trial_type"):
        design_matrices = DesignMatrices(subject_id=subject_id)
        design_matrix, events_df = design_matrices.get_design_matrix(run, event)

        if run == -1:
            bold_images = []
            for run in range(1, 7):
                input_subject = InputSubject(subject_id)
                ni_img = input_subject.bold_img(run, space=self.space)
                bold_images.append(ni_img)
            ni_img = concat_imgs(bold_images)
            run = -1
            mask_img = InputSubject(subject_id).mask_img(run=1, space=self.space)
        else:
            input_subject= InputSubject(subject_id)
            ni_img = input_subject.bold_img(run, space=self.space)
            mask_img = InputSubject(subject_id).mask_img(run=run, space=self.space)

        self.fmri_glm = FirstLevelModel(
            t_r=self.tr,
            signal_scaling=False,
            minimize_memory=False,
            high_pass=0.01,
            mask_img=mask_img,
        )


        fmri_glm_run = self.fmri_glm.fit(ni_img, design_matrices=design_matrix)
        glm_parameters = fmri_glm_run.get_params()


        if run == -1:
            events = EventRecorder(subject_id).merge_events_all_runs(event)
        else:
            events = EventRecorder(subject_id).get_events(run, event)

        lsa_events_df = events.copy()
        conditions = lsa_events_df[column_name].unique()
        store_condition_counter = {c: 0 for c in conditions}
        trial_conditions = lsa_events_df["trial_type"].unique()
        condition_counter = {c: 0 for c in trial_conditions}
        for i_trial, trial in lsa_events_df.iterrows():
            trial_condition = trial["trial_type"]
            condition_counter[trial_condition] += 1


            trial_name = f"{trial_condition}__{condition_counter[trial_condition]:03d}"
            lsa_events_df.loc[i_trial, "trial_type"] = trial_name

        lsa_glm = FirstLevelModel(**glm_parameters)
        lsa_glm.fit(ni_img, lsa_events_df)

        lsa_beta_maps = []
        labels = {'trial_type': []}
        trialwise_conditions = lsa_events_df["trial_type"].unique()
        for condition in trialwise_conditions:
            beta_map = lsa_glm.compute_contrast(condition,
                                                output_type="effect_size")

            condition_name = condition.split("__")[0]
            lsa_beta_maps.append(beta_map)
            labels['trial_type'].append(condition)


        lsa_beta_maps = image.concat_imgs(lsa_beta_maps)

        sub_str, _ = run_string(subject_id, 1)

        outdir = FMRI_OUTPUTS +  event + "/" + sub_str  +'/beta_series_lsa/'
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        lsa_beta_maps.to_filename(outdir + f"{event}_beta_series_lsa_" + str(self.space) + "_" + str(run) + ".nii.gz")
        joblib.dump(labels, outdir + f"{event}_labels_" + str(run) + ".pkl")
        return lsa_beta_maps, labels

    def get_lss_beta_series_maps(self, subject_id, run, event, column_names=[]):


        design_matrices = DesignMatrices(subject_id=subject_id)
        design_matrix, events_df = design_matrices.get_design_matrix(run, event)

        if run == -1:
            bold_images = []
            for run in range(1, 7):
                if subject_id == 31 and run == 1:
                    continue
                input_subject = InputSubject(subject_id)
                ni_img = input_subject.bold_img(run, space=self.space)
                bold_images.append(ni_img)
            ni_img = concat_imgs(bold_images)
            run = -1
        else:
            input_subject= InputSubject(subject_id)
            ni_img = input_subject.bold_img(run, space=self.space)

        mask_img = InputSubject(subject_id).mask_img(run=2, space=self.space)

        self.fmri_glm = FirstLevelModel(
            t_r=self.tr,
            signal_scaling=False,
            minimize_memory=False,
            high_pass=0.01,
            mask_img=mask_img,
        )

        fmri_glm_run = self.fmri_glm.fit(ni_img, design_matrices=design_matrix)
        glm_parameters = fmri_glm_run.get_params()

        lss_design_matrices = []

        lss_beta_maps = []
        labels = {'trial_type': []}
        for column_name in column_names:
            labels[column_name] = []


        for i_trial in range(events_df.shape[0]):
            lss_events_df, trial_condition = lss_transformer(events_df, i_trial)


            lss_glm = FirstLevelModel(**glm_parameters)
            lss_glm.fit(ni_img, lss_events_df)


            lss_design_matrices.append(lss_glm.design_matrices_[0])

            beta_map = lss_glm.compute_contrast(
                trial_condition,
                output_type="effect_size",
            )

            lss_beta_maps.append(beta_map)


            labels['trial_type'].append(trial_condition)

            for column_name in column_names:
                column_condition = events_df.loc[i_trial, column_name]
                labels[column_name].append(column_condition)


        lss_beta_maps = image.concat_imgs(lss_beta_maps)

        sub_str, _ = run_string(subject_id, 1)

        outdir = FMRI_OUTPUTS + event + '/' + sub_str + '/beta_series_lss/'
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        lss_beta_maps.to_filename(outdir + f"{event}_beta_series_lss_" + str(self.space) + "_" + str(run) + ".nii.gz")
        joblib.dump(labels, outdir + f"{event}_labels_" + str(run) + ".pkl")
        return lss_beta_maps, labels


    def load_beta_series_maps(self, subject_id, run, event, series_type='lss'):
        sub_str, _ = run_string(subject_id, run)
        outdir = FMRI_OUTPUTS +  event + '/' + sub_str + '/beta_series_' + series_type + '/'
        print(outdir)
        beta_maps = load_img(outdir + f"{event}_beta_series_" + series_type + "_" + str(self.space) + "_" + str(run) + ".nii.gz")
        labels = joblib.load(outdir + f"{event}_labels_" + str(run) + ".pkl")
        return beta_maps, labels


if __name__ == "__main__":
    subject_id = int(sys.argv[1])
    run_num = int(sys.argv[2])
    event = sys.argv[3]
    series_type = sys.argv[4]
    space = sys.argv[5] if len(sys.argv) > 5 else "MNI"
    column_names = []

    if series_type == "lss":
        BetaSeriesModeling(space=space).get_lss_beta_series_maps(subject_id, run_num, event=event, column_names=column_names)
    elif series_type == "lsa":
        BetaSeriesModeling(space=space).get_lsa_beta_series_maps(subject_id, run_num, event=event)


