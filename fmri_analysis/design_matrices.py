# Canonical-HRF design construction from model-derived events. The current design includes
# cosine drift terms and, for concatenated runs, session indicators; it does not add motion
# regressors.
import pandas as pd
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'events'))
from fmri_datautils import *

from event_recorder import * 

from nilearn.glm.first_level import make_first_level_design_matrix

from matplotlib import pyplot as plt
from nilearn.plotting import plot_design_matrix

import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from sklearn.decomposition import PCA


class DesignMatrices:
    def __init__(self, subject_id):
        self.subject_id = subject_id
        self.tr = 1.12
        self.n_scans = 650
        self.n_runs = 6
        self.hrf_model = 'spm'
        self.drift_model = 'polynomial'
        self.drift_order = 3


    import numpy as np


    def get_design_matrix(self, run, event):
        event_recorder = EventRecorder(self.subject_id)
        # Concatenation uses six 650-volume runs on one continuous time axis.
        if run == -1:
            events = event_recorder.merge_events_all_runs(event)
            frame_times = (np.arange(self.n_scans * 6) * self.tr).astype(np.float32)
            n_scans_per_session = [650, 650, 650, 650, 650, 650]
            session_breaks = np.zeros((len(frame_times), len(n_scans_per_session)))
            current_scan = 0

            for session in range(len(n_scans_per_session)):
                session_breaks[current_scan:current_scan + n_scans_per_session[session], session] = 1
                current_scan += n_scans_per_session[session]

            design_matrix = make_first_level_design_matrix(
                frame_times,
                events,
                high_pass=0.0078,
                drift_model="cosine",
                # Five run indicators plus the intercept encode six run baselines without adding
                # six redundant indicators.
                add_regs=session_breaks[:, :5],
                add_reg_names=["session_1", "session_2", "session_3", "session_4", "session_5"],


                hrf_model=self.hrf_model,
            )

        # The single-run branch also omits motion confounds; do not infer their inclusion from
        # fMRIPrep preprocessing.
        else:
            if event.startswith("composite_"): 
                events = event_recorder.get_composite_events(run, event)
            else:
                events = event_recorder.get_events(run, event)
            frame_times = np.arange(self.n_scans) * self.tr

            design_matrix = make_first_level_design_matrix(
                frame_times,
                events,
                high_pass=0.0078,
                drift_model="cosine",


                hrf_model=self.hrf_model,
            )


        print(events)
        return design_matrix, events


    def plotting_design_matrix(self, run, event):
        X, events = self.get_design_matrix(run, event)

        fig, ax1 = plt.subplots(figsize=(10, 6), nrows=1, ncols=1)
        plot_design_matrix(X, ax=ax1)
        plt.show()


if __name__ == "__main__":

    event = "chosen_alt_goal_value_momentum"

    event = "chosen_subgoal_value_momentum"


    event = "stay_switch_goal_vs_subgoal_composite"


    event = "beta_series_goal_action_outcome"


    event = "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_with_neg"
    event = "beta_series_goal_action_current_outcome_rsa"
    event = "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_td_persistence"
    dm = DesignMatrices(subject_id=13)
    dm.plotting_design_matrix(run=-1, event=event)


