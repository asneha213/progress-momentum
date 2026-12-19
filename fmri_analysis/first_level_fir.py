# FIR participant stage: represent each selected event with separate TR-delay bins instead of a
# canonical HRF. Output names encode bin count, duration mode, and epoch-main-effect settings.
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix
from nilearn.image import concat_imgs

from event_recorder import EventRecorder
from fir_utils import (
    DEFAULT_FIR_EVENT,
    clean_regressor_list,
    default_fir_regressors_for_event,
    ensure_dir,
    fir_column_name,
    fir_contrast_name,
    fir_event_name,
    MODEL_COMPARISON_EVENTS,
)
from input_data import InputSubject, run_string


class FirstLevelFIR:
    def __init__(
        self,
        tr=1.12,
        n_scans=650,
        n_runs=6,
        n_bins=10,
        smoothing=5,
        space="MNI",
        duration_mode="tr",
        add_epoch_main_effects=True,
    ):
        self.tr = tr
        self.n_scans = n_scans
        self.n_runs = n_runs
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.space = space
        self.duration_mode = duration_mode
        self.add_epoch_main_effects = add_epoch_main_effects

    @property
    def fir_delays(self):
        return list(range(self.n_bins))

    def output_event_name(self, event):
        return fir_event_name(
            event,
            self.n_bins,
            self.duration_mode,
            epoch_main_effects=self.add_epoch_main_effects,
        )

    def output_dir(self, subject_id, event):
        sub_str, _ = run_string(subject_id, -1)
        return os.path.join(self._fmri_outputs(), self.output_event_name(event), sub_str)

    @staticmethod
    def _fmri_outputs():
        from fmri_datautils import FMRI_OUTPUTS

        return FMRI_OUTPUTS.rstrip("/")

    def _load_all_runs(self, subject_id):
        bold_images = []
        input_subject = InputSubject(subject_id)
        for run in range(1, self.n_runs + 1):
            bold_images.append(input_subject.bold_img(run, space=self.space))
        return concat_imgs(bold_images)

    def _events_all_runs(self, subject_id, event):
        event_recorder = EventRecorder(subject_id)
        try:
            events = event_recorder.merge_events_all_runs(event)
        except UnboundLocalError:
            events = self._merge_model_comparison_events_all_runs(event_recorder, event)
        events = events.copy()
        if self.duration_mode == "tr":
            events["duration"] = self.tr
        elif self.duration_mode == "stick":
            events["duration"] = 0.0
        elif self.duration_mode == "original":
            pass
        else:
            raise ValueError(
                "duration_mode must be one of 'tr', 'stick', or 'original'."
            )
        keep_cols = ["onset", "duration", "trial_type"]
        if "modulation" in events.columns and not events["modulation"].isna().all():
            keep_cols.append("modulation")
        events = events[keep_cols]
        if self.add_epoch_main_effects:
            events = self._add_epoch_main_effects(events)
        return events

    def _merge_model_comparison_events_all_runs(self, event_recorder, event):
        model_name, event_names = self._model_comparison_event_spec(event)
        all_events = []
        duration_run = self.tr * self.n_scans
        for run in range(1, self.n_runs + 1):
            event_list = [
                event_recorder.get_modulated_event(run, name, model_name=model_name)
                for name in event_names
            ]
            run_events = pd.concat(event_list, ignore_index=True)
            run_events["onset"] = run_events["onset"] + (run - 1) * duration_run
            all_events.append(run_events)
        return pd.concat(all_events, ignore_index=True)

    def _model_comparison_event_spec(self, event):
        if event == MODEL_COMPARISON_EVENTS["momentum"]:
            model_name = "momentum_learn_alt_goal"
            goal_reg = "chosen_goal_value"
            alt_goal_reg = "alt_goal_value"
        elif event == MODEL_COMPARISON_EVENTS["prospective"]:
            model_name = "prospective"
            goal_reg = "chosen_goal_value"
            alt_goal_reg = "alt_goal_value"
        elif event == MODEL_COMPARISON_EVENTS["progress"]:
            model_name = "momentum_learn_alt_goal"
            goal_reg = "chosen_goal_progress"
            alt_goal_reg = "alt_goal_progress"
        else:
            raise ValueError(f"No FIR fallback composite-event spec for {event!r}.")

        event_names = [
            f"{goal_reg}_at_goal_onset_time",
            f"{alt_goal_reg}_at_goal_onset_time",
            "chosen_subgoal_value_at_goal_onset_time",
            "alt_subgoal_value_at_goal_onset_time",
            "chosen_goal_perseveration_at_goal_onset_time",
            "subgoal_switch_given_goal_stay_at_goal_onset_time",
            f"{goal_reg}_at_action_onset_time",
            f"{alt_goal_reg}_at_action_onset_time",
            "chosen_subgoal_value_at_action_onset_time",
            "alt_subgoal_value_at_action_onset_time",
            "chosen_goal_perseveration_at_action_onset_time",
            "subgoal_switch_given_goal_stay_at_action_onset_time",
            f"{goal_reg}_at_outcome_onset_time",
            "chosen_subgoal_value_at_outcome_onset_time",
            f"{alt_goal_reg}_at_outcome_onset_time",
            "alt_subgoal_value_at_outcome_onset_time",
            "chosen_goal_perseveration_at_outcome_onset_time",
            "subgoal_switch_given_goal_stay_at_outcome_onset_time",
            "chosen_goal_delta_at_outcome_onset_time",
            "chosen_subgoal_delta_at_outcome_onset_time",
        ]
        return model_name, event_names

    # Add one unmodulated event per epoch/onset, avoiding duplicates across parametric
    # regressors.
    def _add_epoch_main_effects(self, events):
        all_events = [events.copy()]
        trial_type = events["trial_type"].astype(str)
        for epoch in ["goal", "action", "outcome"]:
            epoch_mask = trial_type.str.endswith(f"_at_{epoch}_onset_time")
            if not epoch_mask.any():
                continue
            epoch_events = (
                events.loc[epoch_mask, ["onset", "duration"]]
                .drop_duplicates(subset=["onset"])
                .copy()
            )
            epoch_events["trial_type"] = f"main_{epoch}_onset"
            if "modulation" in events.columns:
                epoch_events["modulation"] = 1.0
            all_events.append(epoch_events)
        return (
            pd.concat(all_events, ignore_index=True)
            .sort_values("onset")
            .reset_index(drop=True)
        )

    # Expand event regressors into FIR delays and include run indicators for the concatenated
    # scans.
    def make_design_matrix(self, subject_id, event):
        events = self._events_all_runs(subject_id, event)
        frame_times = (np.arange(self.n_scans * self.n_runs) * self.tr).astype(np.float32)

        n_scans_per_session = [self.n_scans] * self.n_runs
        session_breaks = np.zeros((len(frame_times), self.n_runs))
        current_scan = 0
        for session, n_session_scans in enumerate(n_scans_per_session):
            session_breaks[current_scan : current_scan + n_session_scans, session] = 1
            current_scan += n_session_scans

        design_matrix = make_first_level_design_matrix(
            frame_times,
            events,
            high_pass=0.0078,
            drift_model="cosine",
            add_regs=session_breaks[:, : self.n_runs - 1],
            add_reg_names=[f"session_{i}" for i in range(1, self.n_runs)],
            # Delay indices are measured in scans; multiply by TR to interpret their times in
            # seconds.
            hrf_model="fir",
            fir_delays=self.fir_delays,
        )
        return design_matrix, events

    def fit(self, subject_id, event, load_glm=False):
        sub_str, run_str = run_string(subject_id, -1)
        run_out_dir = ensure_dir(self.output_dir(subject_id, event))
        glm_path = os.path.join(
            run_out_dir, f"{run_str}_fwhm-{self.smoothing}_glm.pkl"
        )

        design_matrix, events = self.make_design_matrix(subject_id, event)
        if load_glm and os.path.exists(glm_path):
            fmri_glm = joblib.load(glm_path)
        else:
            ni_img = self._load_all_runs(subject_id)
            model = FirstLevelModel(
                t_r=self.tr,
                drift_model="cosine",
                signal_scaling=False,
                minimize_memory=False,
                high_pass=0.01,
                smoothing_fwhm=self.smoothing,
            )
            fmri_glm = model.fit(ni_img, design_matrices=design_matrix)
            joblib.dump(fmri_glm, glm_path)

        design_matrix.to_csv(os.path.join(run_out_dir, f"{run_str}_design_matrix.csv"))
        events.to_csv(os.path.join(run_out_dir, f"{run_str}_events.tsv"), sep="\t", index=False)
        return fmri_glm, design_matrix

    # Export a separate effect map for each selected regressor and delay bin.
    def compute_fir_contrasts(self, subject_id, event, regressors=None, load_glm=False):
        regressors = (
            default_fir_regressors_for_event(event)
            if regressors is None
            else clean_regressor_list(regressors)
        )
        fmri_glm, design_matrix = self.fit(subject_id, event, load_glm=load_glm)

        sub_str, run_str = run_string(subject_id, -1)
        run_out_dir = self.output_dir(subject_id, event)
        columns = design_matrix.columns.tolist()

        rows = []
        for regressor in regressors:
            for bin_idx in range(self.n_bins):
                column = fir_column_name(regressor, bin_idx)
                if column not in columns:
                    raise ValueError(
                        f"Missing FIR column {column!r}. Available columns include:\n"
                        + "\n".join(columns[:80])
                    )

                contrast_val = np.zeros(len(columns))
                contrast_val[columns.index(column)] = 1.0
                contrast_name = fir_contrast_name(regressor, bin_idx)
                output_dir = ensure_dir(os.path.join(run_out_dir, contrast_name))
                summary_stats = fmri_glm.compute_contrast(
                    contrast_val, output_type="all"
                )
                for stat_name, img in summary_stats.items():
                    img.to_filename(
                        os.path.join(
                            output_dir,
                            f"{run_str}_fwhm-{self.smoothing}_{stat_name}.nii.gz",
                        )
                    )
                rows.append(
                    {
                        "subject_id": subject_id,
                        "regressor": regressor,
                        "bin": bin_idx,
                        "time_s": bin_idx * self.tr,
                        "contrast_name": contrast_name,
                        "design_column": column,
                    }
                )

        pd.DataFrame(rows).to_csv(
            os.path.join(run_out_dir, f"{run_str}_fir_contrasts.csv"), index=False
        )


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Fit a composite-event FIR first-level GLM and save bin-wise maps."
    )
    parser.add_argument("subject_id", type=int)
    parser.add_argument("--event", default=DEFAULT_FIR_EVENT)
    parser.add_argument("--regressors", nargs="*", default=None)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--smoothing", type=int, default=5)
    parser.add_argument("--space", default="MNI")
    parser.add_argument(
        "--duration-mode",
        choices=["tr", "stick", "original"],
        default="tr",
        help="FIR event duration handling. 'tr' matches 1-bin/TR events.",
    )
    parser.add_argument(
        "--no-epoch-main-effects",
        action="store_true",
        help="Disable unmodulated goal/action/outcome FIR main-effect regressors.",
    )
    parser.add_argument("--load-glm", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    print(f"Subject_id {args.subject_id}")
    add_epoch_main_effects = not args.no_epoch_main_effects
    print(
        "FIR event "
        + fir_event_name(
            args.event,
            args.n_bins,
            args.duration_mode,
            epoch_main_effects=add_epoch_main_effects,
        )
    )
    FirstLevelFIR(
        n_bins=args.n_bins,
        smoothing=args.smoothing,
        space=args.space,
        duration_mode=args.duration_mode,
        add_epoch_main_effects=add_epoch_main_effects,
    ).compute_fir_contrasts(
        args.subject_id,
        args.event,
        regressors=args.regressors,
        load_glm=args.load_glm,
    )
