# Bridge from behavioral model replay to fMRI regressors: assign event onsets, durations,
# amplitudes, and matching contrasts. Event-name strings also determine output/cache directory
# names.
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../analysis/src")

from create_model_parameter_df import ModelParameterDF
from fmri_datautils import get_run_start_time
from input_data import *

import pandas as pd
import numpy as np


def get_contrast_name(contrast):
    """
    Contrast is a tuple ([trial_type_1, trial_type_2], [1, 0])
    """
    contrast_name = contrast[2]
    return contrast_name


class Events:
    
    def __init__(self, subject_id):
        self.subject_id = subject_id

        
    def get_run_df(self, run, model_name):
        """
        Retrieve the DataFrame for a specific run and model.
        If model_name is None, it retrieves the default model DataFrame.
        """
        model_df = ModelParameterDF(self.subject_id, model_name, data_type='fmri')
        run_df = model_df.create_df()

        run_df = run_df[run_df["run_num"] == run]
        return run_df

        
    def clean_events_df(self, events_df):

        if 'duration' in events_df.columns and events_df['duration'].isnull().any():
            events_df['duration'] = events_df['duration'].fillna(1)
        
        events_df = events_df.dropna(subset=['onset']).reset_index(drop=True)
        events_df = events_df.dropna(subset=['trial_type']).reset_index(drop=True)
        events_df = events_df.dropna()
        return events_df

        
    # Expand each trial into one event row per modulator, retaining the same onset/duration
    # across that trial's columns.
    def make_events_df(self, run_df, onsets, durations, columns):

        events_df = pd.DataFrame({
            "onset": onsets.repeat(len(columns)).reset_index(drop=True),
            "trial_type": columns * len(run_df),
            "duration": durations.repeat(len(columns)).reset_index(drop=True),
            "modulation": run_df[columns].values.flatten()
        })

        events_df = self.clean_events_df(events_df)
        return events_df


    # Convert behavioral timestamps to run-relative seconds; stick events use zero duration.
    def single_modulator_event(self, run, model_name, event_name, stick=False):
        """
        Events to probe the chosen subgoal progress.
        """

        run_df = self.get_run_df(run, model_name)
        run_df['prev_outcome_onset_time'] = run_df['outcome_onset_time'].shift(1)
        run_start_time = get_run_start_time(self.subject_id, run)
        columns = [event_name]
        onset = event_name.split('_at_')[1]
        onsets = run_df[onset] - run_start_time
        if onset == "goal_onset_time":
            durations = run_df["goal_rt"]
        elif onset == "action_onset_time":
            durations = run_df["action_rt"]
        elif onset == "prev_outcome_onset_time" or onset == "outcome_onset_time":
            run_df['outcome_duration'] = 2.25
            durations = run_df['outcome_duration']

        if stick:
            run_df['zero_duration'] = 0.0
            durations = run_df['zero_duration']

        events_df = self.make_events_df(run_df, onsets, durations, columns)
        events_df['trial_type'] = event_name
        return events_df


    def stay_switch_goal_vs_subgoal_composite(self, run, model_name, reduce=True, onset="all"):
        run_df = self.get_run_df(run, model_name)


        subgoal_same = run_df['subgoal_selected'] == run_df['subgoal_selected'].shift()
        run_df['subgoal_type'] = subgoal_same.map({True: 'sg_P', False: 'sg_S'})
        run_df.loc[0, 'subgoal_type'] = 'sg_S'


        goal_same = run_df['goal_selected'] == run_df['goal_selected'].shift()
        run_df['goal_type'] = goal_same.map({True: 'g_P', False: 'g_S'})
        run_df.loc[0, 'goal_type'] = 'g_S'


        def reduce_trial_type(row):
            if row['goal_type'] == 'g_S':
                return 'g_S'
            elif row['subgoal_type'] == 'sg_P':
                return 'g_P_sg_P'
            else:
                return 'g_P_sg_S'
            
        def intact_trial_type(row):
            return row['goal_type'] + '_' + row['subgoal_type']

        if reduce:
            run_df['trial_type'] = run_df.apply(reduce_trial_type, axis=1)
            reduced_types = ['g_S', 'g_P_sg_P', 'g_P_sg_S']
        else:
            run_df['trial_type'] = run_df.apply(intact_trial_type, axis=1)
            reduced_types = [
                'g_P_sg_P', 'g_P_sg_S', 'g_S_sg_P', 'g_S_sg_S'
            ]

        run_df['outcome_duration'] = 2.25
        run_df['prev_outcome_onset_time'] = run_df['outcome_onset_time'].shift(1)


        if onset == "all":

            onset_types = [
                ('goal_onset_time', 'goal_rt', '_G'),
                ('action_onset_time', 'action_rt', '_A'),
                ('prev_outcome_onset_time', 'outcome_duration', '_O')
            ]
        elif onset == "goal":
            onset_types = [
                ('goal_onset_time', 'goal_rt', '_G'),
            ]
        elif onset == "action":
            onset_types = [
                ('action_onset_time', 'action_rt', '_A'),
            ]
        elif onset == "prev_outcome":
            onset_types = [
                ('prev_outcome_onset_time', 'outcome_duration', '_O')
            ]

        all_events = []

        for onset_col, rt_col, suffix in onset_types:
            events_df = run_df[[onset_col, rt_col, 'trial_type']].rename(
                columns={onset_col: 'onset', rt_col: 'duration'}
            )
            events_df['onset'] = events_df['onset'] - get_run_start_time(self.subject_id, run)
            events_df['trial_type'] = events_df['trial_type'] + suffix
            events_df['trial_type'] = pd.Categorical(
                events_df['trial_type'],
                categories=[tt + suffix for tt in reduced_types]
            )
            events_df = self.clean_events_df(events_df)
            all_events.append(events_df)

        combined_df = pd.concat(all_events, ignore_index=True)
        combined_df = combined_df.sort_values(by='onset').reset_index(drop=True)

        return combined_df

    def stay_switch_goal_vs_subgoal_composite_stick(self, run, model_name, reduce=True, onset="all"):
        """
        Same as stay_switch_goal_vs_subgoal_composite but with stick durations (0.0) instead of RT.
        """
        run_df = self.get_run_df(run, model_name)


        subgoal_same = run_df['subgoal_selected'] == run_df['subgoal_selected'].shift()
        run_df['subgoal_type'] = subgoal_same.map({True: 'sg_P', False: 'sg_S'})
        run_df.loc[0, 'subgoal_type'] = 'sg_S'


        goal_same = run_df['goal_selected'] == run_df['goal_selected'].shift()
        run_df['goal_type'] = goal_same.map({True: 'g_P', False: 'g_S'})
        run_df.loc[0, 'goal_type'] = 'g_S'


        def reduce_trial_type(row):
            if row['goal_type'] == 'g_S':
                return 'g_S'
            elif row['subgoal_type'] == 'sg_P':
                return 'g_P_sg_P'
            else:
                return 'g_P_sg_S'
            
        def intact_trial_type(row):
            return row['goal_type'] + '_' + row['subgoal_type']

        if reduce:
            run_df['trial_type'] = run_df.apply(reduce_trial_type, axis=1)
            reduced_types = ['g_S', 'g_P_sg_P', 'g_P_sg_S']
        else:
            run_df['trial_type'] = run_df.apply(intact_trial_type, axis=1)
            reduced_types = [
                'g_P_sg_P', 'g_P_sg_S', 'g_S_sg_P', 'g_S_sg_S'
            ]

        run_df['outcome_duration'] = 2.25
        run_df['prev_outcome_onset_time'] = run_df['outcome_onset_time'].shift(1)
        run_df['zero_duration'] = 0.0

        if onset == "all":
            onset_types = [
                ('goal_onset_time', '_G'),
                ('action_onset_time', '_A'),
                ('prev_outcome_onset_time', '_O')
            ]
        elif onset == "goal":
            onset_types = [
                ('goal_onset_time', '_G'),
            ]
        elif onset == "action":
            onset_types = [
                ('action_onset_time', '_A'),
            ]
        elif onset == "prev_outcome":
            onset_types = [
                ('prev_outcome_onset_time', '_O')
            ]

        all_events = []

        for onset_col, suffix in onset_types:
            events_df = run_df[[onset_col, 'trial_type']].copy()
            events_df = events_df.rename(columns={onset_col: 'onset'})
            events_df['duration'] = run_df['zero_duration']
            events_df['onset'] = events_df['onset'] - get_run_start_time(self.subject_id, run)
            events_df['trial_type'] = events_df['trial_type'] + suffix
            events_df['trial_type'] = pd.Categorical(
                events_df['trial_type'],
                categories=[tt + suffix for tt in reduced_types]
            )
            events_df = self.clean_events_df(events_df)
            all_events.append(events_df)

        combined_df = pd.concat(all_events, ignore_index=True)
        combined_df = combined_df.sort_values(by='onset').reset_index(drop=True)

        return combined_df

    def get_beta_events_for_goal_action_outcome(self, run, model_name, label_col="goal_selected", previous_outcome=False, rsa=False):
        run_df = self.get_run_df(run, model_name)

        run_df['outcome_duration'] = 2.25
        run_df['prev_outcome_onset_time'] = run_df['outcome_onset_time'].shift(1)


        run_df['goal_fixation_onset_time'] = run_df['goal_onset_time'] - run_df['goal_onset_jitter']
        run_df['action_fixation_onset_time'] = run_df['action_onset_time'] - run_df['action_onset_jitter']
        run_df['option_selected'] = run_df['goal_selected'] + "_" + run_df['subgoal_selected']


        subgoal_same = run_df['subgoal_selected'] == run_df['subgoal_selected'].shift()
        run_df['subgoal_switch_type'] = subgoal_same.map({True: 'sg_P', False: 'sg_S'})
        run_df.loc[0, 'subgoal_switch_type'] = 'sg_S'


        goal_same = run_df['goal_selected'] == run_df['goal_selected'].shift()
        run_df['goal_switch_type'] = goal_same.map({True: 'g_P', False: 'g_S'})
        run_df.loc[0, 'goal_switch_type'] = 'g_S'


        def reduce_trial_type(row):
            if row['goal_switch_type'] == 'g_S':
                return 'g_S'
            elif row['subgoal_switch_type'] == 'sg_P':
                return 'g_P_sg_P'
            else:
                return 'g_P_sg_S'
        run_df['switch_type'] = run_df.apply(reduce_trial_type, axis=1)

        run_start_time = get_run_start_time(self.subject_id, run)


        if previous_outcome == True:
            event_info = {
                'G': ('goal_onset_time', 'goal_rt', label_col),
                'A': ('action_onset_time', 'action_rt', label_col),
                'PO': ('prev_outcome_onset_time', 'outcome_duration', label_col),
            }
        else:
            event_info = {
                'G': ('goal_onset_time', 'goal_rt', label_col),
                'A': ('action_onset_time', 'action_rt', label_col),
                'O': ('outcome_onset_time', 'outcome_duration', label_col),
            }

        if rsa==True:
            if previous_outcome==True:
                event_info = {
                    'G': ('goal_onset_time', 'goal_rt'),
                    'A': ('action_onset_time', 'action_rt'),
                    'PO': ('prev_outcome_onset_time', 'outcome_duration'),
                }
            else:
                event_info = {
                    'G': ('goal_onset_time', 'goal_rt'),
                    'A': ('action_onset_time', 'action_rt'),
                    'O': ('outcome_onset_time', 'outcome_duration'),
                }


        all_events = []

        if rsa==False:
            for event_name, (onset_col, duration_col, label_col) in event_info.items():
                temp = run_df[[onset_col, duration_col, label_col]].copy()
                temp.columns = ['onset', 'duration', 'label']
                temp['trial_type'] = event_name
                temp = temp[['onset', 'duration', 'trial_type', 'label']]
                all_events.append(temp)
        else:
            for event_name, (onset_col, duration_col) in event_info.items():
                temp = run_df[[onset_col, duration_col, "goal_selected", "subgoal_selected", "key_selected", "alien_selected", "alt_goal_selected", "alt_subgoal_selected", "goal_switch_type", "subgoal_switch_type"]].copy()
                temp.columns = ['onset', 'duration', 'goal_selected', 'subgoal_selected', 'key_selected', 'alien_selected', 'alt_goal_selected', 'alt_subgoal_selected', 'goal_switch_type', 'subgoal_switch_type']
                temp['trial_type'] = event_name
                temp = temp[['onset', 'duration', 'trial_type', 'goal_selected', 'subgoal_selected', 'key_selected', 'alien_selected', 'alt_goal_selected', 'alt_subgoal_selected', 'goal_switch_type', 'subgoal_switch_type']]
                all_events.append(temp)

        events_df = pd.concat(all_events, ignore_index=True).sort_values(by='onset').reset_index(drop=True)
        events_df = events_df.dropna(subset=['onset']).reset_index(drop=True)
        events_df = events_df.dropna(subset=['trial_type']).reset_index(drop=True)
        events_df = events_df.dropna(subset=['duration']).reset_index(drop=True)

        events_df['onset'] = events_df['onset'] - run_start_time
        print("Length of events df: ", len(events_df))
        print(events_df['trial_type'])
        return events_df

 
class EventRecorder:
    
    def __init__(self, subject_id):
        self.subject_id = subject_id
        self.events = Events(subject_id)

    
    def get_events(self, run, event_name, model_name="momentum_learn_alt_goal", modulation=True, save=False):
        """
        This method is a placeholder for the actual implementation of event retrieval.
        It should return a DataFrame containing the events for the specified run and event name.
        """


        if event_name == "stay_switch_goal_vs_subgoal_composite" or event_name == "ppi-stay_switch_goal_vs_subgoal_composite":
            events = self.events.stay_switch_goal_vs_subgoal_composite(run, "momentum_learn_alt_goal")
        elif event_name == "stay_switch_goal_vs_subgoal_composite_stick":
            events = self.events.stay_switch_goal_vs_subgoal_composite_stick(run, "momentum_learn_alt_goal")


        elif event_name == "beta_series_goal_action_outcome":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", previous_outcome=True)
        elif event_name == "beta_series_goal_action_outcome_goal_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="goal_selected", previous_outcome=True)
        elif event_name == "beta_series_goal_action_outcome_subgoal_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="subgoal_selected", previous_outcome=True)
        elif event_name == "beta_series_goal_action_outcome_option_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="option_selected", previous_outcome=True)
        elif event_name == "beta_series_goal_action_outcome_key_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="key_selected", previous_outcome=True)
        elif event_name == "beta_series_goal_action_outcome_alien_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="alien_selected", previous_outcome=True)
        elif event_name == "beta_series_goal_action_outcome_switch_type":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="switch_type", previous_outcome=True)

        elif event_name == "beta_series_goal_action_current_outcome":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_goal_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="goal_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_subgoal_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="subgoal_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_alt_goal_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="alt_goal_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_alt_subgoal_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="alt_subgoal_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_option_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="option_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_key_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="key_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_alien_selected":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="alien_selected", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_switch_type":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col="switch_type", previous_outcome=False)
        elif event_name == "beta_series_goal_action_current_outcome_rsa":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col=None, previous_outcome=False, rsa=True)
        elif event_name == "beta_series_goal_action_outcome_rsa":
                events = self.events.get_beta_events_for_goal_action_outcome(run, "momentum_learn_alt_goal", label_col=None, previous_outcome=True, rsa=True)


        if 'modulation' in events:
            for trial_type in events['trial_type'].unique():
                trial_type_events = events[events['trial_type'] == trial_type].copy()
                modulation = trial_type_events['modulation']
                trial_type_events['modulation'] = (modulation - modulation.mean()) / modulation.std()
                events.loc[trial_type_events.index, 'modulation'] = trial_type_events['modulation']

        if save:
            sub_str, _ = run_string(subject_id, run)
            outdir = FMRI_OUTPUTS + event_name + '/' + sub_str + '/'
            if not os.path.exists(outdir):
                os.makedirs(outdir)
            events.to_csv(outdir + f'run_{run}.tsv', sep='\t', index=False)
            print(f"Events saved to {outdir + f'run_{run}.tsv'}")
        return events


    def get_modulated_event(self, run, event_name, model_name="momentum_learn_alt_goal", stick=False):
        events = self.events.single_modulator_event(run, model_name, event_name, stick=stick)
        if 'modulation' in events:
            for trial_type in events['trial_type'].unique():
                trial_type_events = events[events['trial_type'] == trial_type].copy()
                modulation = trial_type_events['modulation']
                trial_type_events['modulation'] = (modulation - modulation.mean()) / modulation.std()
                events.loc[trial_type_events.index, 'modulation'] = trial_type_events['modulation']
        return events


    # Dispatch on the event-name configuration and build the matching regressor/contrast
    # definitions.
    def get_composite_events(self, run, event_name, save=False, return_contrasts=False):
        self.event_name = event_name


        def get_base_contrasts(trial_types):
            contrasts = []
            for trial_type in trial_types:
                contrasts.append(([trial_type], [1], f'{trial_type}'))
            return contrasts


        if event_name == "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance":

            event_names = [
                            "chosen_goal_value_at_goal_onset_time",
                           "alt_goal_value_at_goal_onset_time",
                           "chosen_subgoal_value_at_goal_onset_time",
                           "alt_subgoal_value_at_goal_onset_time",
                           'chosen_goal_perseveration_at_goal_onset_time',
                           'subgoal_switch_given_goal_stay_at_goal_onset_time',

                            "chosen_goal_value_at_action_onset_time",
                            "alt_goal_value_at_action_onset_time",
                           "chosen_subgoal_value_at_action_onset_time",
                           "alt_subgoal_value_at_action_onset_time",
                           'chosen_goal_perseveration_at_action_onset_time',
                           'subgoal_switch_given_goal_stay_at_action_onset_time',

                           "chosen_goal_value_at_outcome_onset_time",
                           "chosen_subgoal_value_at_outcome_onset_time",
                           "alt_goal_value_at_outcome_onset_time",
                           "alt_subgoal_value_at_outcome_onset_time",
                           'chosen_goal_perseveration_at_outcome_onset_time',
                           'subgoal_switch_given_goal_stay_at_outcome_onset_time',
                           'chosen_goal_delta_at_outcome_onset_time',
                           'chosen_subgoal_delta_at_outcome_onset_time'
                           ]

            event_list = []
            for event_name in event_names:
                event_list.append(self.get_modulated_event(run, event_name, model_name="momentum_learn_alt_goal"))

            events = pd.concat(event_list, ignore_index=True)
            contrasts = get_base_contrasts(trial_types=event_names)
            contrasts += [
                (['chosen_goal_value_at_goal_onset_time', 'alt_goal_value_at_goal_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_goal_onset_time'),
                (['chosen_subgoal_value_at_action_onset_time', 'alt_subgoal_value_at_action_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_action_onset_time'),
                (['chosen_goal_value_at_outcome_onset_time', 'alt_goal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_outcome_onset_time'),
                (['chosen_subgoal_value_at_outcome_onset_time', 'alt_subgoal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_outcome_onset_time'),
                (['chosen_goal_perseveration_at_goal_onset_time'], [-1], 'neg_chosen_goal_perseveration_at_goal_onset_time')
            ]


        if event_name == "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_progress":

            event_names = [
                            "chosen_goal_value_at_goal_onset_time",
                            "chosen_goal_progress_at_goal_onset_time",
                           "alt_goal_value_at_goal_onset_time",
                           "chosen_subgoal_value_at_goal_onset_time",
                           "alt_subgoal_value_at_goal_onset_time",
                           'chosen_goal_perseveration_at_goal_onset_time',
                           'subgoal_switch_given_goal_stay_at_goal_onset_time',

                            "chosen_goal_value_at_action_onset_time",
                            "chosen_goal_progress_at_action_onset_time",
                            "alt_goal_value_at_action_onset_time",
                           "chosen_subgoal_value_at_action_onset_time",
                           "alt_subgoal_value_at_action_onset_time",
                           'chosen_goal_perseveration_at_action_onset_time',
                           'subgoal_switch_given_goal_stay_at_action_onset_time',

                           "chosen_goal_value_at_outcome_onset_time",
                           "chosen_goal_progress_at_outcome_onset_time",
                           "chosen_subgoal_value_at_outcome_onset_time",
                           "alt_goal_value_at_outcome_onset_time",
                           "alt_subgoal_value_at_outcome_onset_time",
                           'chosen_goal_perseveration_at_outcome_onset_time',
                           'subgoal_switch_given_goal_stay_at_outcome_onset_time',
                           'chosen_goal_delta_at_outcome_onset_time',
                           'chosen_subgoal_delta_at_outcome_onset_time'
                           ]

            event_list = []
            for event_name in event_names:
                event_list.append(self.get_modulated_event(run, event_name, model_name="momentum_learn_alt_goal"))

            events = pd.concat(event_list, ignore_index=True)
            contrasts = get_base_contrasts(trial_types=event_names)
            contrasts += [
                (['chosen_goal_value_at_goal_onset_time', 'alt_goal_value_at_goal_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_goal_onset_time'),
                (['chosen_subgoal_value_at_action_onset_time', 'alt_subgoal_value_at_action_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_action_onset_time'),
                (['chosen_goal_value_at_outcome_onset_time', 'alt_goal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_outcome_onset_time'),
                (['chosen_subgoal_value_at_outcome_onset_time', 'alt_subgoal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_outcome_onset_time'),
                (['chosen_goal_perseveration_at_goal_onset_time'], [-1], 'neg_chosen_goal_perseveration_at_goal_onset_time')
            ]

        elif event_name == "composite_goal_subgoal_events_with_progress_at_goal_action_outcome_onset_with_switch_perseverance":

            event_names = [
                            "chosen_goal_progress_at_goal_onset_time",
                           "alt_goal_progress_at_goal_onset_time",
                           "chosen_subgoal_value_at_goal_onset_time",
                           "alt_subgoal_value_at_goal_onset_time",
                           'chosen_goal_perseveration_at_goal_onset_time',
                           'subgoal_switch_given_goal_stay_at_goal_onset_time',

                            "chosen_goal_progress_at_action_onset_time",
                            "alt_goal_progress_at_action_onset_time",
                           "chosen_subgoal_value_at_action_onset_time",
                           "alt_subgoal_value_at_action_onset_time",
                           'chosen_goal_perseveration_at_action_onset_time',
                           'subgoal_switch_given_goal_stay_at_action_onset_time',

                           "chosen_goal_progress_at_outcome_onset_time",
                           "alt_goal_progress_at_outcome_onset_time",
                           "chosen_subgoal_value_at_outcome_onset_time",
                           "alt_subgoal_value_at_outcome_onset_time",
                           'chosen_goal_perseveration_at_outcome_onset_time',
                           'subgoal_switch_given_goal_stay_at_outcome_onset_time',
                           'chosen_goal_delta_at_outcome_onset_time',
                           'chosen_subgoal_delta_at_outcome_onset_time'
                           ]

            event_list = []
            for event_name in event_names:
                event_list.append(self.get_modulated_event(run, event_name, model_name="momentum_learn_alt_goal"))

            events = pd.concat(event_list, ignore_index=True)
            contrasts = get_base_contrasts(trial_types=event_names)
            contrasts += [
                (['chosen_goal_progress_at_goal_onset_time', 'alt_goal_progress_at_goal_onset_time'], [1, -1], 'chosen_vs_alt_goal_progress_at_goal_onset_time'),
                (['chosen_subgoal_value_at_action_onset_time', 'alt_subgoal_value_at_action_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_action_onset_time'),
                (['chosen_goal_value_at_outcome_onset_time', 'alt_goal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_outcome_onset_time'),
                (['chosen_subgoal_value_at_outcome_onset_time', 'alt_subgoal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_outcome_onset_time'),
                (['chosen_goal_perseveration_at_goal_onset_time'], [-1], 'neg_chosen_goal_perseveration_at_goal_onset_time')
            ]

        elif event_name == "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_stick":

            event_names = [
                            "chosen_goal_value_at_goal_onset_time",
                           "alt_goal_value_at_goal_onset_time",
                           "chosen_subgoal_value_at_goal_onset_time",
                           "alt_subgoal_value_at_goal_onset_time",
                           'subgoal_switch_given_goal_stay_at_goal_onset_time',
                           'chosen_goal_perseveration_at_goal_onset_time',
                           'goal_rt_at_goal_onset_time',

                            "chosen_goal_value_at_action_onset_time",
                            "alt_goal_value_at_action_onset_time",
                           "chosen_subgoal_value_at_action_onset_time",
                           "alt_subgoal_value_at_action_onset_time",
                           'chosen_goal_perseveration_at_action_onset_time',
                           'subgoal_switch_given_goal_stay_at_action_onset_time',
                             'subgoal_rt_at_action_onset_time',

                           "chosen_goal_value_at_outcome_onset_time",
                           "chosen_subgoal_value_at_outcome_onset_time",
                           "alt_goal_value_at_outcome_onset_time",
                           "alt_subgoal_value_at_outcome_onset_time",
                           'chosen_goal_perseveration_at_outcome_onset_time',
                           'subgoal_switch_given_goal_stay_at_outcome_onset_time',
                           'chosen_goal_delta_at_outcome_onset_time',
                           'chosen_subgoal_delta_at_outcome_onset_time'
                           ]

        elif event_name == "composite_goal_subgoal_events_at_goal_action_prev_outcome_onset_with_switch_perseverance":

            event_names = [
                            "chosen_goal_value_at_goal_onset_time",
                           "alt_goal_value_at_goal_onset_time",
                           "chosen_subgoal_value_at_goal_onset_time",
                           "alt_subgoal_value_at_goal_onset_time",
                           'chosen_goal_perseveration_at_goal_onset_time',
                           'subgoal_switch_given_goal_stay_at_goal_onset_time',

                            "chosen_goal_value_at_action_onset_time",
                            "alt_goal_value_at_action_onset_time",
                           "chosen_subgoal_value_at_action_onset_time",
                           "alt_subgoal_value_at_action_onset_time",
                           'chosen_goal_perseveration_at_action_onset_time',
                           'subgoal_switch_given_goal_stay_at_action_onset_time',

                           "chosen_goal_value_at_prev_outcome_onset_time",
                           "chosen_subgoal_value_at_prev_outcome_onset_time",
                           "alt_goal_value_at_prev_outcome_onset_time",
                           "alt_subgoal_value_at_prev_outcome_onset_time",
                           'chosen_goal_perseveration_at_prev_outcome_onset_time',
                           'subgoal_switch_given_goal_stay_at_prev_outcome_onset_time',
                           ]

            event_list = []
            for event_name in event_names:
                event_list.append(self.get_modulated_event(run, event_name, model_name="momentum_learn_alt_goal"))

            events = pd.concat(event_list, ignore_index=True)
            contrasts = get_base_contrasts(trial_types=event_names)
            contrasts += [
                (['chosen_goal_value_at_goal_onset_time', 'alt_goal_value_at_goal_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_goal_onset_time'),
                (['chosen_subgoal_value_at_action_onset_time', 'alt_subgoal_value_at_action_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_action_onset_time'),
                (['chosen_goal_value_at_prev_outcome_onset_time', 'alt_goal_value_at_prev_outcome_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_prev_outcome_onset_time'),
                (['chosen_subgoal_value_at_prev_outcome_onset_time', 'alt_subgoal_value_at_prev_outcome_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_prev_outcome_onset_time')
            ]

        elif event_name.startswith("composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_progress_"):

            model_name = event_name.removeprefix('composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_progress_')
            event_names = [
                            "chosen_goal_value_at_goal_onset_time",
                           "alt_goal_value_at_goal_onset_time",
                           "chosen_subgoal_value_at_goal_onset_time",
                           "alt_subgoal_value_at_goal_onset_time",
                           'chosen_goal_perseveration_at_goal_onset_time',
                           'subgoal_switch_given_goal_stay_at_goal_onset_time',

                            "chosen_goal_value_at_action_onset_time",
                            "alt_goal_value_at_action_onset_time",
                           "chosen_subgoal_value_at_action_onset_time",
                           "alt_subgoal_value_at_action_onset_time",
                           'chosen_goal_perseveration_at_action_onset_time',
                           'subgoal_switch_given_goal_stay_at_action_onset_time',

                           "chosen_goal_value_at_outcome_onset_time",
                           "chosen_subgoal_value_at_outcome_onset_time",
                           "alt_goal_value_at_outcome_onset_time",
                           "alt_subgoal_value_at_outcome_onset_time",
                           'chosen_goal_perseveration_at_outcome_onset_time',
                           'subgoal_switch_given_goal_stay_at_outcome_onset_time',
                           'chosen_goal_delta_at_outcome_onset_time',
                           'chosen_subgoal_delta_at_outcome_onset_time'
                           ]

            event_list = []
            for event_name in event_names:
                event_list.append(self.get_modulated_event(run, event_name, model_name=model_name))

            events = pd.concat(event_list, ignore_index=True)
            contrasts = get_base_contrasts(trial_types=event_names)
            contrasts += [
                (['chosen_goal_value_at_goal_onset_time', 'alt_goal_value_at_goal_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_goal_onset_time'),
                (['chosen_subgoal_value_at_action_onset_time', 'alt_subgoal_value_at_action_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_action_onset_time'),
                (['chosen_goal_value_at_outcome_onset_time', 'alt_goal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_goal_value_at_outcome_onset_time'),
                (['chosen_subgoal_value_at_outcome_onset_time', 'alt_subgoal_value_at_outcome_onset_time'], [1, -1], 'chosen_vs_alt_subgoal_value_at_outcome_onset_time')
            ]


        sub_str, _ = run_string(self.subject_id, run)
        outdir = FMRI_OUTPUTS + self.event_name + '/' + sub_str + '/'
        if not os.path.exists(outdir):
            os.makedirs(outdir)
        events.to_csv(outdir + f'run_{run}.tsv', sep='\t', index=False)
        print(f"Composite events saved to {outdir + f'run_{run}.tsv'}")


        if return_contrasts == True:
            return contrasts
        return events


    # Place run-relative events on the concatenated time axis used by run--1 designs.
    def merge_events_all_runs(self, event_name):
        t_r = 1.12
        num_volumes = 650
        duration_run = t_r * num_volumes

        all_events = pd.DataFrame(columns=['onset', 'duration', 'trial_type', 'label', 'modulation'])
        for run in range(1, 7):
            if event_name.startswith("composite_"):
                events = self.get_composite_events(run, event_name)
            else:
                events = self.get_events(run, event_name)
            events['onset'] = events['onset'] + (run - 1) * duration_run
            all_events = pd.concat([all_events, events], ignore_index=True)


        if all_events['modulation'].isna().all():
            all_events = all_events.drop(columns='modulation')
        return all_events
    
    def get_event_contrasts_individual(self, event_name):
        """
        Get individual contrasts for stay_switch_goal_vs_subgoal_composite.
        Returns a list of contrast tuples: (trial_types, weights, contrast_name)
        """
        if event_name == "stay_switch_goal_vs_subgoal_composite" or event_name == "ppi-stay_switch_goal_vs_subgoal_composite" or event_name == "stay_switch_goal_vs_subgoal_composite_stick"    :
            contrasts = []
            

            contrasts.append((['g_S_G', 'g_P_sg_P_G', 'g_P_sg_S_G'], [1, -0.5, -0.5], 'goal_switch_vs_stay-goal'))
            contrasts.append((['g_S_A', 'g_P_sg_P_A', 'g_P_sg_S_A'], [1, -0.5, -0.5], 'goal_switch_vs_stay-action'))
            contrasts.append((['g_S_O', 'g_P_sg_P_O', 'g_P_sg_S_O'], [1, -0.5, -0.5], 'goal_switch_vs_stay-outcome'))


            contrasts.append((['g_P_sg_S_G', 'g_P_sg_P_G'], [1, -1], 'subgoal_switch_vs_stay-goal'))
            contrasts.append((['g_P_sg_S_A', 'g_P_sg_P_A'], [1, -1], 'subgoal_switch_vs_stay-action'))
            contrasts.append((['g_P_sg_S_O', 'g_P_sg_P_O'], [1, -1], 'subgoal_switch_vs_stay-outcome'))


            contrasts.append((['g_S_O', 'g_P_sg_P_O', 'g_P_sg_S_O', 'g_P_sg_S_G', 'g_P_sg_P_G'], [1, -0.5, -0.5, -1, 1], 'goal_switch_vs_stay-outcome_subgoal_switch_vs_stay-goal'))
            contrasts.append((['g_S_G', 'g_P_sg_P_G', 'g_P_sg_S_G', 'g_P_sg_S_A', 'g_P_sg_P_A'], [1, -0.5, -0.5, -1, 1], 'goal_switch_vs_stay-outcome_subgoal_switch_vs_stay-goal'))

        return contrasts


    def get_event_contrasts(self, event_name):

        if event_name.startswith("composite_"):
            contrasts = self.get_composite_events(run=1, event_name=event_name, return_contrasts=True)
        else:
            contrasts = self.get_event_contrasts_individual(event_name)
        return contrasts
    
        
if __name__ == "__main__":
    model_name = "momentum_learn_alt_goal"


    import platform

    if platform.node() == "Snehas-MacBook-Air-2.local":


        for subject_id in ACTIVE_PREPROCESSED:


            for event_name in ['chosen_goal_prob_persistence', 'chosen_goal_prob_momentum', 'chosen_goal_prob_prospective']:
                    for run in range(1, 7):
                        event = EventRecorder(subject_id)
                        events_df = event.get_events(run, event_name, save=True)
                    

    else:
        print("Running on server")
        subject_id = int(sys.argv[1])
        event_name = sys.argv[2]
        save = True
        event = EventRecorder(subject_id)
        for run in range(1, 7):
            if event_name.startswith("composite_"):
                print(f"Running composite event {event_name} for run {run}")
                events = event.get_composite_events(run, event_name, save=save)
            else:
                events = event.get_events(run, event_name, save=save)
