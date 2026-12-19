# Behavioral figure helpers operating on participant trial tables. Methods cover observed or
# simulated behavior; the active calls in the entry point determine which figures are generated.
import os
import sys
import pickle
import glob
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "src/")
from src.create_behavior_dataframe import *
from src.create_model_parameter_df import *
from src.datautils import *
from src.measures import SubjectMeasure

import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import matplotlib.gridspec as gridspec
import numpy as np
import textwrap

import pandas as pd
import pingouin as pg
from scipy.stats import chi2_contingency


class PlotMeasures:
    def __init__(self, data_type, read_from_csv=True):
        self.data_type = data_type
        if not read_from_csv:
            self.df = get_all_subjects_concatenated_model_dataframe(data_type=self.data_type)
            pass
        else:

            behavior_dataframe_csv = CACHE_DIR + "all_subjects_model_parameters_" + self.data_type + ".csv"


            self.df = pd.read_csv(behavior_dataframe_csv)


        if data_type == "online":
            data = get_subject_data_from_id(experiment=0, subject_id=0, data_type=self.data_type)
            print(data['block_type_data'])
            print(data['block_counts'])
            self.experiment = 'H2'
            self.figure_dir = FIGURES_TOPICS
        elif data_type == "fmri":
            self.experiment = 'H1'
            self.figure_dir = FIGURES_FMRI


    def plot_switching_characteristics(self, goal_type="subgoal"):
        """
        Characterize switches in goal/subgoal selection patterns using pandas operations.
        
        Parameters:
        goal_type (str): Type of analysis - "goal" or "subgoal"
        """
        df = self.df.copy()
        

        df['goal_selected'] = df['goal_selected'].replace('BR', 'OB')
        

        df = df.sort_values(by=['subject_id', 'block_num', 'trial_num'])
        

        df['prev_goal'] = df.groupby(['subject_id', 'block_num'])['goal_selected'].shift(1)
        df['prev_subgoal'] = df.groupby(['subject_id', 'block_num'])['subgoal_selected'].shift(1)
        

        df['prev_goal'] = df['prev_goal'].replace('BR', 'OB')
        

        def get_prev_goal_progress(row):
            prev_goal = row['prev_goal']
            if pd.isna(prev_goal):
                return np.nan
            

            goal_for_progress = 'BR' if prev_goal == 'OB' else prev_goal
            progress_col = f'{goal_for_progress}_progress_post'
            
            if progress_col in row:
                return row[progress_col]
            else:
                return np.nan
        
        df['prev_goal_progress'] = df.apply(get_prev_goal_progress, axis=1)
        

        df = df.dropna(subset=['prev_goal', 'prev_subgoal'])
        

        def get_relevant_alternative_subgoals_for_subgoals():
            """
            Get subgoals of other goals that go together with the subgoal of a given goal
            """
            subgoal_rel_subgoal = {
                ("SH", "G"): ["S", "C"],
                ("BR", "G"): ["M"],
                ("OB", "G"): ["M"],
                ("BR", "C"): ["M", "S", "C"],
                ("OB", "C"): ["M", "S", "C"],
                ("HO", "C"): ["S", "G"],
                ("SH", "M"): ["S", "C"],
                ("HO", "M"): ["G"],
                ("BR", "S"): ["C", "M"],
                ("OB", "S"): ["C", "M"],
                ("HO", "S"): ["S", "C", "G"]
            }
            return subgoal_rel_subgoal
        
        def get_relevant_goals_for_subgoals():
            subgoal_rel_goal = {
                "G": ["SH", "BR", "OB"],
                "C": ["HO", "BR", "OB"],
                "M": ["SH", "HO"],
                "S": ["BR", "OB", "HO"]
            }
            return subgoal_rel_goal
        
        if goal_type == "subgoal":

            def classify_subgoal_switch(row):
                current_goal = row['goal_selected']
                prev_goal = row['prev_goal']
                current_subgoal = row['subgoal_selected']
                prev_subgoal = row['prev_subgoal']
                goal_progress = row['goal_progress_pre'] if 'goal_progress_pre' in row else None
                
                if current_subgoal == prev_subgoal and current_goal == prev_goal:
                    return 0
                elif current_subgoal == prev_subgoal and current_goal != prev_goal:
                    return 1
                elif current_subgoal != prev_subgoal and current_goal == prev_goal:
                    return 2
                else:

                    relevant_alt_subgoals = get_relevant_alternative_subgoals_for_subgoals()
                    

                    prev_key = (prev_goal, prev_subgoal)
                    
                    if prev_key in relevant_alt_subgoals:
                        relevant_subgoals = relevant_alt_subgoals[prev_key]
                        
                        if current_subgoal in relevant_subgoals:

                            if goal_progress and current_goal in goal_progress:
                                goal_prog = goal_progress[current_goal]
                                if current_subgoal in goal_prog:

                                    current_progress = goal_prog[current_subgoal][0]
                                    max_progress = goal_prog[current_subgoal][1] 
                                    if current_progress < max_progress:
                                        return 3
                                    else:
                                        return 4
                                else:
                                    return 3
                            else:
                                return 3
                        else:

                            if 'prev_goal_progress' in row and not pd.isna(row['prev_goal_progress']) and row['prev_goal_progress'] == 6:
                                return -1
                            else:
                                return 4
                    else:

                        if 'prev_goal_progress' in row and not pd.isna(row['prev_goal_progress']) and row['prev_goal_progress'] == 6:
                            return -1
                        else:
                            return 4
            
            df['switch_category'] = df.apply(classify_subgoal_switch, axis=1)
            
            labels = [
                "Staying with the same subgoal and goal",
                "Staying with the subgoal, but switching the goal",
                "Switching to the subgoal of the same goal", 
                "Switching to the subgoal of relevant alternate goal",
                "Switching to the subgoal of irrelevant alternate goal"
            ]


        elif goal_type == "goal":

            def classify_goal_switch(row):
                current_goal = row['goal_selected']
                prev_goal = row['prev_goal']
                current_subgoal = row['subgoal_selected']
                prev_subgoal = row['prev_subgoal']


                if pd.isna(current_goal) or current_goal is None:
                    goal_for_progress = None
                else:
                    goal_for_progress = 'BR' if str(current_goal) == 'OB' else str(current_goal)
                
                if goal_for_progress is not None:
                    progress_col = goal_for_progress + '_progress'
                    goal_progress = row[progress_col] if progress_col in row else None
                else:
                    goal_progress = None
                
                if current_goal == prev_goal and current_subgoal == prev_subgoal:
                    return 0
                elif current_goal == prev_goal and current_subgoal != prev_subgoal:


                    goal_for_progress = 'BR' if prev_goal == 'OB' else prev_goal
                    prev_subgoal_progress_col = f'{prev_subgoal}_progress_{goal_for_progress}'
                    

                    if prev_subgoal_progress_col in row and row[prev_subgoal_progress_col] == 1:
                        print("Ola")
                        return 2
                    else:
                        return 1
                elif current_goal != prev_goal and current_subgoal == prev_subgoal:

                    return -1
                elif current_goal != prev_goal and current_subgoal != prev_subgoal:


                    relevant_goals_for_subgoals = get_relevant_goals_for_subgoals()
                    

                    if current_subgoal in relevant_goals_for_subgoals:
                        relevant_goals = relevant_goals_for_subgoals[current_subgoal]
                        

                        if (current_goal in relevant_goals and prev_goal in relevant_goals):


                            if goal_progress < 6:
                                return 3
                            else:
                                return -1
                        else:

                            if 'prev_goal_progress' in row and not pd.isna(row['prev_goal_progress']) and row['prev_goal_progress'] == 6:
                                return -1
                            else:
                                return 4
            
            df['switch_category'] = df.apply(classify_goal_switch, axis=1)
            
            labels = [
                "Staying with goal and subgoal",
                "Staying with goal and switching subgoal",
                "Subgoal switch due to termination (goal stays same)",
                "Switching to subgoal of relevant alternate goal", 
                "Switching to subgoal of irrelevant alternate goal"
            ]
        

        df['prev_action_outcome'] = df.groupby(['subject_id', 'block_num'])['action_outcome'].shift(1)
        

        df_with_outcome = df.dropna(subset=['prev_action_outcome'])
        

        df_with_outcome = df_with_outcome[df_with_outcome['switch_category'] != -1]
        

        df_success = df_with_outcome[df_with_outcome['prev_action_outcome'] == 1].copy()
        df_failure = df_with_outcome[df_with_outcome['prev_action_outcome'] == 0].copy()
        
        def calculate_proportions_for_dataframe(data_df, outcome_type):
            """Helper function to calculate proportions for a given dataframe"""
            subject_proportions = []
            subjects = data_df['subject_id'].unique()
            

            print(f"\nOverall switch category distribution for {goal_type} (Previous outcome = {outcome_type}):")
            category_counts = data_df['switch_category'].value_counts().sort_index()
            for cat, count in category_counts.items():
                if cat >= 0 and cat < len(labels):
                    print(f"  Category {cat} ({labels[int(cat)]}): {count} instances")
                elif cat == -1 or cat == -1.0:
                    print(f"  Category {cat} (Previous goal was completed): {count} instances")
            
            for subject in subjects:
                subject_data = data_df[data_df['subject_id'] == subject]

                subject_data = subject_data[subject_data['switch_category'] != -1]
                total_switches = len(subject_data)
                
                if total_switches > 0:
                    proportions = []
                    for category in range(len(labels)):
                        count = len(subject_data[subject_data['switch_category'] == category])
                        proportion = count / total_switches
                        proportions.append(proportion)
                    subject_proportions.append(proportions)
            
            return np.array(subject_proportions) if subject_proportions else np.array([])
        

        data_success = calculate_proportions_for_dataframe(df_success, "Success")
        data_failure = calculate_proportions_for_dataframe(df_failure, "Failure")
        

        from scipy import stats
        
        significance_results = []
        if len(data_success) > 0 and len(data_failure) > 0:
            for i in range(len(labels)):
                success_values = data_success[:, i]
                failure_values = data_failure[:, i]
                

                try:
                    t_stat, p_value = stats.ttest_rel(success_values, failure_values)
                except:

                    t_stat, p_value = stats.ttest_ind(success_values, failure_values)
                
                significance_results.append(p_value)
        else:
            significance_results = [1.0] * len(labels)
        

        print(f"\n{goal_type.capitalize()} switching t-test statistics (Success vs Failure):")
        print("="*80)
        
        if len(data_success) > 0 and len(data_failure) > 0:

            total_goal_switches_success = data_success[:, 3] + data_success[:, 4]
            total_goal_switches_failure = data_failure[:, 3] + data_failure[:, 4]
            

            subgoal_switches_success = data_success[:, 2] + data_success[:, 1]
            subgoal_switches_failure = data_failure[:, 2] + data_failure[:, 1]
            

            try:
                t_stat_goal, p_value_goal = stats.ttest_rel(total_goal_switches_success, total_goal_switches_failure)
                test_type_goal = "Paired t-test"
            except:
                t_stat_goal, p_value_goal = stats.ttest_ind(total_goal_switches_success, total_goal_switches_failure)
                test_type_goal = "Independent t-test"
            

            try:
                t_stat_subgoal, p_value_subgoal = stats.ttest_rel(subgoal_switches_success, subgoal_switches_failure)
                test_type_subgoal = "Paired t-test"
            except:
                t_stat_subgoal, p_value_subgoal = stats.ttest_ind(subgoal_switches_success, subgoal_switches_failure)
                test_type_subgoal = "Independent t-test"
            

            df_goal = len(total_goal_switches_success) - 1 if test_type_goal == "Paired t-test" else len(total_goal_switches_success) + len(total_goal_switches_failure) - 2
            df_subgoal = len(subgoal_switches_success) - 1 if test_type_subgoal == "Paired t-test" else len(subgoal_switches_success) + len(subgoal_switches_failure) - 2
            

            print(f"\n1. PROPORTION OF TOTAL GOAL SWITCHES (Categories 3 + 4):")
            print(f"   Previous outcome SUCCESS: M = {total_goal_switches_success.mean():.4f}, SD = {total_goal_switches_success.std():.4f}")
            print(f"   Previous outcome FAILURE: M = {total_goal_switches_failure.mean():.4f}, SD = {total_goal_switches_failure.std():.4f}")
            print(f"   {test_type_goal}: t({df_goal}) = {t_stat_goal:.4f}, p = {p_value_goal:.6f}")
            

            if p_value_goal < 0.001:
                sig_level_goal = "***"
            elif p_value_goal < 0.01:
                sig_level_goal = "**"
            elif p_value_goal < 0.05:
                sig_level_goal = "*"
            else:
                sig_level_goal = "ns"
            print(f"   Significance: {sig_level_goal}")
            

            if test_type_goal == "Paired t-test":
                diff = total_goal_switches_success - total_goal_switches_failure
                cohens_d_goal = diff.mean() / diff.std()
            else:
                pooled_std = np.sqrt(((len(total_goal_switches_success) - 1) * total_goal_switches_success.var() + 
                                     (len(total_goal_switches_failure) - 1) * total_goal_switches_failure.var()) / 
                                    (len(total_goal_switches_success) + len(total_goal_switches_failure) - 2))
                cohens_d_goal = (total_goal_switches_success.mean() - total_goal_switches_failure.mean()) / pooled_std
            print(f"   Effect size (Cohen's d): {cohens_d_goal:.4f}")
            

            print(f"\n2. PROPORTION OF SUBGOAL SWITCHES (Categories 2 + 3):")
            print(f"   Previous outcome SUCCESS: M = {subgoal_switches_success.mean():.4f}, SD = {subgoal_switches_success.std():.4f}")
            print(f"   Previous outcome FAILURE: M = {subgoal_switches_failure.mean():.4f}, SD = {subgoal_switches_failure.std():.4f}")
            print(f"   {test_type_subgoal}: t({df_subgoal}) = {t_stat_subgoal:.4f}, p = {p_value_subgoal:.6f}")
            

            if p_value_subgoal < 0.001:
                sig_level_subgoal = "***"
            elif p_value_subgoal < 0.01:
                sig_level_subgoal = "**"
            elif p_value_subgoal < 0.05:
                sig_level_subgoal = "*"
            else:
                sig_level_subgoal = "ns"
            print(f"   Significance: {sig_level_subgoal}")
            

            if test_type_subgoal == "Paired t-test":
                diff = subgoal_switches_success - subgoal_switches_failure
                cohens_d_subgoal = diff.mean() / diff.std()
            else:
                pooled_std = np.sqrt(((len(subgoal_switches_success) - 1) * subgoal_switches_success.var() + 
                                     (len(subgoal_switches_failure) - 1) * subgoal_switches_failure.var()) / 
                                    (len(subgoal_switches_success) + len(subgoal_switches_failure) - 2))
                cohens_d_subgoal = (subgoal_switches_success.mean() - subgoal_switches_failure.mean()) / pooled_std
            print(f"   Effect size (Cohen's d): {cohens_d_subgoal:.4f}")
            

            print(f"\n3. COMPARISON: TOTAL GOAL SWITCHES vs SUBGOAL SWITCHES (Within Conditions):")
            

            try:
                t_stat_success_comparison, p_value_success_comparison = stats.ttest_rel(total_goal_switches_success, subgoal_switches_success)
                test_type_success_comparison = "Paired t-test"
            except:
                t_stat_success_comparison, p_value_success_comparison = stats.ttest_ind(total_goal_switches_success, subgoal_switches_success)
                test_type_success_comparison = "Independent t-test"
            

            df_success_comparison = len(total_goal_switches_success) - 1 if test_type_success_comparison == "Paired t-test" else len(total_goal_switches_success) + len(subgoal_switches_success) - 2
            
            print(f"\n   SUCCESS condition - Total Goal Switches vs Subgoal Switches:")
            print(f"   Total Goal Switches (3+4): M = {total_goal_switches_success.mean():.4f}, SD = {total_goal_switches_success.std():.4f}")
            print(f"   Subgoal Switches (2+1): M = {subgoal_switches_success.mean():.4f}, SD = {subgoal_switches_success.std():.4f}")
            print(f"   {test_type_success_comparison}: t({df_success_comparison}) = {t_stat_success_comparison:.4f}, p = {p_value_success_comparison:.6f}")
            

            if p_value_success_comparison < 0.001:
                sig_level_success_comparison = "***"
            elif p_value_success_comparison < 0.01:
                sig_level_success_comparison = "**"
            elif p_value_success_comparison < 0.05:
                sig_level_success_comparison = "*"
            else:
                sig_level_success_comparison = "ns"
            print(f"   Significance: {sig_level_success_comparison}")
            

            if test_type_success_comparison == "Paired t-test":
                diff_success = total_goal_switches_success - subgoal_switches_success
                cohens_d_success_comparison = diff_success.mean() / diff_success.std()
            else:
                pooled_std_success = np.sqrt(((len(total_goal_switches_success) - 1) * total_goal_switches_success.var() + 
                                             (len(subgoal_switches_success) - 1) * subgoal_switches_success.var()) / 
                                            (len(total_goal_switches_success) + len(subgoal_switches_success) - 2))
                cohens_d_success_comparison = (total_goal_switches_success.mean() - subgoal_switches_success.mean()) / pooled_std_success
            print(f"   Effect size (Cohen's d): {cohens_d_success_comparison:.4f}")
            

            try:
                t_stat_failure_comparison, p_value_failure_comparison = stats.ttest_rel(total_goal_switches_failure, subgoal_switches_failure)
                test_type_failure_comparison = "Paired t-test"
            except:
                t_stat_failure_comparison, p_value_failure_comparison = stats.ttest_ind(total_goal_switches_failure, subgoal_switches_failure)
                test_type_failure_comparison = "Independent t-test"
            

            df_failure_comparison = len(total_goal_switches_failure) - 1 if test_type_failure_comparison == "Paired t-test" else len(total_goal_switches_failure) + len(subgoal_switches_failure) - 2
            
            print(f"\n   FAILURE condition - Total Goal Switches vs Subgoal Switches:")
            print(f"   Total Goal Switches (3+4): M = {total_goal_switches_failure.mean():.4f}, SD = {total_goal_switches_failure.std():.4f}")
            print(f"   Subgoal Switches (2+1): M = {subgoal_switches_failure.mean():.4f}, SD = {subgoal_switches_failure.std():.4f}")
            print(f"   {test_type_failure_comparison}: t({df_failure_comparison}) = {t_stat_failure_comparison:.4f}, p = {p_value_failure_comparison:.6f}")
            

            if p_value_failure_comparison < 0.001:
                sig_level_failure_comparison = "***"
            elif p_value_failure_comparison < 0.01:
                sig_level_failure_comparison = "**"
            elif p_value_failure_comparison < 0.05:
                sig_level_failure_comparison = "*"
            else:
                sig_level_failure_comparison = "ns"
            print(f"   Significance: {sig_level_failure_comparison}")
            

            if test_type_failure_comparison == "Paired t-test":
                diff_failure = total_goal_switches_failure - subgoal_switches_failure
                cohens_d_failure_comparison = diff_failure.mean() / diff_failure.std()
            else:
                pooled_std_failure = np.sqrt(((len(total_goal_switches_failure) - 1) * total_goal_switches_failure.var() + 
                                             (len(subgoal_switches_failure) - 1) * subgoal_switches_failure.var()) / 
                                            (len(total_goal_switches_failure) + len(subgoal_switches_failure) - 2))
                cohens_d_failure_comparison = (total_goal_switches_failure.mean() - subgoal_switches_failure.mean()) / pooled_std_failure
            print(f"   Effect size (Cohen's d): {cohens_d_failure_comparison:.4f}")
            

            print(f"\n4. COMPARISON: TOTAL GOAL SWITCHES vs SUBGOAL SWITCHES (Collapsed over ALL conditions):")
            

            total_goal_switches_combined = np.concatenate([total_goal_switches_success, total_goal_switches_failure])
            subgoal_switches_combined = np.concatenate([subgoal_switches_success, subgoal_switches_failure])
            

            try:
                t_stat_combined_comparison, p_value_combined_comparison = stats.ttest_rel(total_goal_switches_combined, subgoal_switches_combined)
                test_type_combined_comparison = "Paired t-test"
            except:
                t_stat_combined_comparison, p_value_combined_comparison = stats.ttest_ind(total_goal_switches_combined, subgoal_switches_combined)
                test_type_combined_comparison = "Independent t-test"
            

            df_combined_comparison = len(total_goal_switches_combined) - 1 if test_type_combined_comparison == "Paired t-test" else len(total_goal_switches_combined) + len(subgoal_switches_combined) - 2
            
            print(f"\n   ALL conditions combined - Total Goal Switches vs Subgoal Switches:")
            print(f"   Total Goal Switches (3+4): M = {total_goal_switches_combined.mean():.4f}, SD = {total_goal_switches_combined.std():.4f}, N = {len(total_goal_switches_combined)}")
            print(f"   Subgoal Switches (2+1): M = {subgoal_switches_combined.mean():.4f}, SD = {subgoal_switches_combined.std():.4f}, N = {len(subgoal_switches_combined)}")
            print(f"   {test_type_combined_comparison}: t({df_combined_comparison}) = {t_stat_combined_comparison:.4f}, p = {p_value_combined_comparison:.6f}")
            

            if p_value_combined_comparison < 0.001:
                sig_level_combined_comparison = "***"
            elif p_value_combined_comparison < 0.01:
                sig_level_combined_comparison = "**"
            elif p_value_combined_comparison < 0.05:
                sig_level_combined_comparison = "*"
            else:
                sig_level_combined_comparison = "ns"
            print(f"   Significance: {sig_level_combined_comparison}")
            

            if test_type_combined_comparison == "Paired t-test":
                diff_combined = total_goal_switches_combined - subgoal_switches_combined
                cohens_d_combined_comparison = diff_combined.mean() / diff_combined.std()
            else:
                pooled_std_combined = np.sqrt(((len(total_goal_switches_combined) - 1) * total_goal_switches_combined.var() + 
                                              (len(subgoal_switches_combined) - 1) * subgoal_switches_combined.var()) / 
                                             (len(total_goal_switches_combined) + len(subgoal_switches_combined) - 2))
                cohens_d_combined_comparison = (total_goal_switches_combined.mean() - subgoal_switches_combined.mean()) / pooled_std_combined
            print(f"   Effect size (Cohen's d): {cohens_d_combined_comparison:.4f}")
            
            print("="*80)
            
        else:
            print("Insufficient data for t-test analysis")
            print("="*80)
        

        if len(data_success) > 0 and len(data_failure) > 0:

            df_combined = df_with_outcome.copy()
            data_combined = calculate_proportions_for_dataframe(df_combined, "All outcomes")
        elif len(data_success) > 0:
            data_combined = data_success
        elif len(data_failure) > 0:
            data_combined = data_failure
        else:
            data_combined = np.array([])
        
        if len(data_combined) > 0:
            fig1 = plt.figure(figsize=(10, 7))
            ax1 = fig1.add_subplot(1, 1, 1)
            

            wrapped_labels = [textwrap.fill(label, width=15) for label in labels]
            

            means_combined = np.mean(data_combined, axis=0)
            

            x = np.arange(1, len(means_combined) + 1)
            

            for subject_data in data_combined:
                ax1.plot(x, subject_data, color='gray', alpha=0.3, linewidth=1, zorder=1)
                ax1.scatter(x, subject_data, color='gray', alpha=0.3, s=30, zorder=2)
            

            ax1.scatter(x, means_combined, color='red', label='Mean', zorder=5, s=80)
            ax1.plot(x, means_combined, color='red', linestyle='-', linewidth=3, zorder=4)
            

            ax1.set_xticks(x + 0.3)
            ax1.set_xticklabels(wrapped_labels, rotation=30, ha='right', fontsize=14, fontweight='bold')
            ax1.tick_params(axis='y', labelsize=13)
            

            for label in ax1.get_yticklabels():
                label.set_weight('bold')
            

            if self.data_type == "online":
                experiment = 'H2'
            elif self.data_type == "fmri":
                experiment = 'H1'
            
            ax1.set_xlabel("Switch Categories", fontsize=15, fontweight='bold')
            ax1.set_ylabel("Proportion", fontsize=15, fontweight='bold')
            ax1.set_title(f"{goal_type.capitalize()} switching patterns", 
                         fontsize=15, weight='bold')
            

            legend = ax1.legend(prop={'size': 13, 'weight': 'bold'})
            
            ax1.grid(alpha=0.3)
            plt.tight_layout()
            

            plt.savefig(self.figure_dir + f"/switching_characteristics_{goal_type}_combined_experiment_{self.experiment}_lineplot.png", 
                       dpi=300, bbox_inches='tight')
            plt.show()
        

        if len(data_success) > 0 and len(data_failure) > 0:
            fig2 = plt.figure(figsize=(11, 8))
            ax2 = fig2.add_subplot(1, 1, 1)
            

            wrapped_labels = [textwrap.fill(label, width=15) for label in labels]
            
            means_success = np.mean(data_success, axis=0)
            means_failure = np.mean(data_failure, axis=0)
            

            se_success = np.std(data_success, axis=0) / np.sqrt(len(data_success))
            se_failure = np.std(data_failure, axis=0) / np.sqrt(len(data_failure))
            

            x = np.arange(len(labels))
            width = 0.35
            

            bars1 = ax2.bar(x - width/2, means_success, width, yerr=se_success, 
                          label='Success', color='white', alpha=0.8, 
                          edgecolor='black', linewidth=1, capsize=5)
            bars2 = ax2.bar(x + width/2, means_failure, width, yerr=se_failure,
                          label='Failure', color='black', alpha=0.8, 
                          edgecolor='black', linewidth=1, capsize=5)
            

            y_max = max(max(means_success + se_success), max(means_failure + se_failure))


            ax2.set_xticks(x + width)
            ax2.set_xticklabels(wrapped_labels, rotation=30, ha='right', fontsize=14, fontweight='bold')
            ax2.tick_params(axis='y', labelsize=14)
            

            for label in ax2.get_yticklabels():
                label.set_weight('bold')
            
            ax2.set_xlabel("Switch Categories", fontsize=16, fontweight='bold')
            ax2.set_ylabel("Proportion", fontsize=16, fontweight='bold')
            

            if self.data_type == "online":
                experiment = 'H2'
            elif self.data_type == "fmri":
                experiment = 'H1'
            
            ax2.set_title(f"{goal_type.capitalize()} Switching Characteristics by Previous Outcome", 
                        fontsize=16, weight='bold', pad=20)
            

            legend = ax2.legend(title='Previous Action Outcome', loc='upper right', 
                             prop={'size': 14, 'weight': 'bold'})
            legend.get_title().set_fontweight('bold')
            legend.get_title().set_fontsize(14)
            
            ax2.grid(axis='y', alpha=0.3)
            ax2.set_ylim(0, y_max * 1.15)
            
            plt.tight_layout()
            

            plt.savefig(self.figure_dir + f"/switching_characteristics_{goal_type}_by_outcome_experiment_{self.experiment}_barplot.png", 
                       dpi=300, bbox_inches='tight')
            plt.show()
        else:
            print("Insufficient data for success/failure comparison plot")
        

        if goal_type == "goal":
            fig2 = plt.figure(figsize=(16, 12))
            ax3 = fig2.add_subplot(2, 2, 1)
            ax4 = fig2.add_subplot(2, 2, 2)
            ax5 = fig2.add_subplot(2, 2, 3)
            ax6 = fig2.add_subplot(2, 2, 4)
            subplot_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']
            depth_first_title_fontsize = 18
            depth_first_label_fontsize = 18
            depth_first_tick_fontsize = 16
            depth_first_stats_fontsize = 16

            def format_correlation_p_value(p_value):
                if p_value >= 0.05:
                    return rf'$\mathbf{{p = {p_value:.2f}}}$'
                if p_value >= 0.01:
                    return r'$\mathbf{p < 0.05}$'
                if p_value >= 0.001:
                    return r'$\mathbf{p < 0.01}$'
                exp = int(np.ceil(np.log10(p_value)))
                return rf'$\mathbf{{p < 10^{{{exp}}}}}$'

            def format_correlation_stats_text(corr_coef, p_value):
                return rf'$\mathbf{{r = {corr_coef:.2f}}}$' + '\n' + format_correlation_p_value(p_value)
        

        if goal_type == "goal":

            if len(data_success) > 0 and len(data_failure) > 0:


                depth_first_combined = (data_success[:, 0]  + data_failure[:, 0] ) / (data_success[:, 0] + data_failure[:, 0] + data_success[:, 1] + data_failure[:, 1])
                

                total_switches_combined = []
                subjects = df_with_outcome['subject_id'].unique()
                
                for subject in subjects:
                    subject_data = df_with_outcome[df_with_outcome['subject_id'] == subject]

                    switch_categories = subject_data[subject_data['switch_category'].isin([3, 4])]
                    total_switches = len(switch_categories)
                    total_switches_combined.append(total_switches)
                
                total_switches_combined = np.array(total_switches_combined)
                

                ax3.scatter(depth_first_combined, total_switches_combined, color=subplot_colors[0], marker='o', alpha=0.7, s=60, zorder=3)
                

                from scipy.stats import pearsonr
                

                valid_mask = ~(np.isnan(depth_first_combined) | np.isnan(total_switches_combined))
                if np.sum(valid_mask) > 1:
                    corr_coef, p_value = pearsonr(depth_first_combined[valid_mask], total_switches_combined[valid_mask])
                    

                    z = np.polyfit(depth_first_combined[valid_mask], total_switches_combined[valid_mask], 1)
                    p = np.poly1d(z)
                    x_line = np.linspace(depth_first_combined[valid_mask].min(), depth_first_combined[valid_mask].max(), 100)
                    ax3.plot(x_line, p(x_line), '--', color=subplot_colors[0], alpha=0.8, linewidth=2, zorder=2)
                    

                    p_text = format_correlation_p_value(p_value)
                    ax3.text(0.95, 0.95, f'r = {corr_coef:.2f}\n{p_text}', 
                            transform=ax3.transAxes, fontsize=depth_first_stats_fontsize, weight='bold',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                            ha='right', va='top')
            

            ax3.set_xlabel("Depth-First Metric", 
                          fontsize=depth_first_label_fontsize, weight='bold')
            ax3.set_ylabel("Total Goal Switches", fontsize=depth_first_label_fontsize, weight='bold')
            ax3.set_title("A. Depth-First Metric vs Total Goal Switches", fontsize=depth_first_title_fontsize, weight='bold')
            ax3.grid(alpha=0.3)
            

            for label in ax3.get_xticklabels():
                label.set_weight('bold')
            for label in ax3.get_yticklabels():
                label.set_weight('bold')


            for label in ax3.get_xticklabels():
                label.set_fontsize(depth_first_tick_fontsize)
            for label in ax3.get_yticklabels():
                label.set_fontsize(depth_first_tick_fontsize)

            
            if len(data_success) > 0 and len(data_failure) > 0:


                subjects = df_with_outcome['subject_id'].unique()
                irrelevant_minus_relevant_counts = []
                
                for subject in subjects:
                    subject_data = df_with_outcome[df_with_outcome['subject_id'] == subject]

                    relevant_count = len(subject_data[subject_data['switch_category'] == 2])
                    irrelevant_count = len(subject_data[subject_data['switch_category'] == 3])
                    irrelevant_minus_relevant_counts.append(irrelevant_count / (irrelevant_count + relevant_count))
                
                irrelevant_minus_relevant_combined = np.array(irrelevant_minus_relevant_counts)
                

                ax4.scatter(depth_first_combined, irrelevant_minus_relevant_combined, color=subplot_colors[1], marker='s', alpha=0.7, s=60, zorder=3)
                

                valid_mask_4 = ~(np.isnan(depth_first_combined) | np.isnan(irrelevant_minus_relevant_combined))
                if np.sum(valid_mask_4) > 1:
                    corr_coef_4, p_value_4 = pearsonr(depth_first_combined[valid_mask_4], irrelevant_minus_relevant_combined[valid_mask_4])
                    

                    z_4 = np.polyfit(depth_first_combined[valid_mask_4], irrelevant_minus_relevant_combined[valid_mask_4], 1)
                    p_4 = np.poly1d(z_4)
                    x_line_4 = np.linspace(depth_first_combined[valid_mask_4].min(), depth_first_combined[valid_mask_4].max(), 100)
                    ax4.plot(x_line_4, p_4(x_line_4), '--', color=subplot_colors[1], alpha=0.8, linewidth=2, zorder=2)
                    

                    p_text_4 = format_correlation_p_value(p_value_4)
                    ax4.text(0.95, 0.95, f'r = {corr_coef_4:.2f}\n{p_text_4}', 
                            transform=ax4.transAxes, fontsize=depth_first_stats_fontsize, weight='bold',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                            ha='right', va='top')
                

                ax4.set_xlabel("Depth-First Metric", 
                              fontsize=depth_first_label_fontsize, weight='bold')
                ax4.set_ylabel("Irrelevant Alt-Goal Switch Proportion", fontsize=depth_first_label_fontsize, weight='bold')
                ax4.set_title("B. Depth-First Metric vs Irrelevant Alt-Goal Switch Proportion", fontsize=depth_first_title_fontsize, weight='bold')
                ax4.grid(alpha=0.3)
                

                for label in ax4.get_xticklabels():
                    label.set_weight('bold')
                for label in ax4.get_yticklabels():
                    label.set_weight('bold')
            

                for label in ax4.get_xticklabels():
                    label.set_fontsize(depth_first_tick_fontsize)
                for label in ax4.get_yticklabels():
                    label.set_fontsize(depth_first_tick_fontsize)


            subjects = df_with_outcome['subject_id'].unique()
            task_performance = []
            
            for subject in subjects:
                subject_data = df_with_outcome[df_with_outcome['subject_id'] == subject]
                goals_completed = 0
                

                for goal in ['SH', 'BR', 'HO']:
                    progress_col = f'{goal}_progress'
                    progress_post_col = f'{goal}_progress_post'
                    
                    if progress_col in subject_data.columns and progress_post_col in subject_data.columns:

                        for i in range(len(subject_data) - 1):
                            pre_progress = subject_data.iloc[i][progress_col]
                            post_progress = subject_data.iloc[i][progress_post_col]
                            

                            if pre_progress < 6.0 and post_progress >= 6.0:
                                goals_completed += 1
                
                task_performance.append(goals_completed)
            
            task_performance = np.array(task_performance)
            

            ax5.scatter(depth_first_combined, task_performance, color=subplot_colors[2], marker='^', alpha=0.7, s=60, zorder=3)
            

            valid_mask_5 = ~(np.isnan(depth_first_combined) | np.isnan(task_performance))
            if np.sum(valid_mask_5) > 1:
                corr_coef_5, p_value_5 = pearsonr(depth_first_combined[valid_mask_5], task_performance[valid_mask_5])
                

                z_5 = np.polyfit(depth_first_combined[valid_mask_5], task_performance[valid_mask_5], 1)
                p_5 = np.poly1d(z_5)
                x_line_5 = np.linspace(depth_first_combined[valid_mask_5].min(), depth_first_combined[valid_mask_5].max(), 100)
                ax5.plot(x_line_5, p_5(x_line_5), '--', color=subplot_colors[2], alpha=0.8, linewidth=2, zorder=2)
                

                ax5.text(0.95, 0.95, format_correlation_stats_text(corr_coef_5, p_value_5), 
                        transform=ax5.transAxes, fontsize=depth_first_stats_fontsize,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                        ha='right', va='top')
            

            ax5.set_xlabel("Depth-First Metric", 
                          fontsize=depth_first_label_fontsize, weight='bold')
            ax5.set_ylabel("Number of Goals\nCompleted", fontsize=depth_first_label_fontsize, weight='bold')
            ax5.set_title("C. Depth-First Metric vs Task Performance", fontsize=depth_first_title_fontsize, weight='bold')
            ax5.grid(alpha=0.3)
            

            for label in ax5.get_xticklabels():
                label.set_weight('bold')
            for label in ax5.get_yticklabels():
                label.set_weight('bold')

            for label in ax5.get_xticklabels():
                label.set_fontsize(depth_first_tick_fontsize)
            for label in ax5.get_yticklabels():
                label.set_fontsize(depth_first_tick_fontsize)
            

            goal_action_congruence = []
            
            for subject in subjects:
                subject_data = df_with_outcome[df_with_outcome['subject_id'] == subject]
                total_actions = 0
                congruent_actions = 0
                
                for _, trial in subject_data.iterrows():
                    if pd.isna(trial['goal_selected']) or pd.isna(trial['subgoal_selected']):
                        continue
                    
                    goal_selected = trial['goal_selected']
                    action_selected = trial['subgoal_selected']
                    

                    goal_progress = {
                        'SH': {
                            'G': [trial.get('G_progress_SH', 0) * 3, 3],
                            'M': [trial.get('M_progress_SH', 0) * 3, 3],
                            'C': [0, 0],
                            'S': [0, 0]
                        },
                        'BR': {
                            'G': [trial.get('G_progress_BR', 0) * 2, 2],
                            'S': [trial.get('S_progress_BR', 0) * 3, 3],
                            'C': [trial.get('C_progress_BR', 0) * 1, 1],
                            'M': [0, 0]
                        },
                        'HO': {
                            'S': [trial.get('S_progress_HO', 0) * 1, 1],
                            'M': [trial.get('M_progress_HO', 0) * 2, 2],
                            'C': [trial.get('C_progress_HO', 0) * 3, 3],
                            'G': [0, 0]
                        }
                    }
                    

                    relevance = 0
                    if goal_selected == "SH":
                        if action_selected == "S" or action_selected == "C":
                            relevance = 0
                        elif action_selected == "M":
                            if goal_progress[goal_selected]["M"][0] < 3:
                                relevance = 1
                            else:
                                relevance = 0
                        elif action_selected == "G":
                            if goal_progress[goal_selected]["G"][0] < 3:
                                relevance = 1
                            else:
                                relevance = 0
                    elif goal_selected == "HO":
                        if action_selected == "G":
                            relevance = 0
                        elif action_selected == "S":
                            if goal_progress[goal_selected]["S"][0] < 1:
                                relevance = 1
                            else:
                                relevance = 0
                        elif action_selected == "M":
                            if goal_progress[goal_selected]["M"][0] < 2:
                                relevance = 1
                            else:
                                relevance = 0
                        elif action_selected == "C":
                            if goal_progress[goal_selected]["C"][0] < 3:
                                relevance = 1
                            else:
                                relevance = 0
                    elif goal_selected == "BR":
                        if action_selected == "M":
                            relevance = 0
                        elif action_selected == "S":
                            if goal_progress[goal_selected]["S"][0] < 3:
                                relevance = 1
                            else:
                                relevance = 0
                        elif action_selected == "G":
                            if goal_progress[goal_selected]["G"][0] < 2:
                                relevance = 1
                            else:
                                relevance = 0
                        elif action_selected == "C":
                            if goal_progress[goal_selected]["C"][0] < 1:
                                relevance = 1
                            else:
                                relevance = 0
                    
                    total_actions += 1
                    if relevance == 1:
                        congruent_actions += 1
                

                if total_actions > 0:
                    congruence_prop = congruent_actions / total_actions
                else:
                    congruence_prop = 0
                
                goal_action_congruence.append(congruence_prop)
            
            goal_action_congruence = np.array(goal_action_congruence)
            

            ax6.scatter(depth_first_combined, goal_action_congruence, color=subplot_colors[3], marker='D', alpha=0.7, s=60, zorder=3)
            

            valid_mask_6 = ~(np.isnan(depth_first_combined) | np.isnan(goal_action_congruence))
            if np.sum(valid_mask_6) > 1:
                corr_coef_6, p_value_6 = pearsonr(depth_first_combined[valid_mask_6], goal_action_congruence[valid_mask_6])
                

                z_6 = np.polyfit(depth_first_combined[valid_mask_6], goal_action_congruence[valid_mask_6], 1)
                p_6 = np.poly1d(z_6)
                x_line_6 = np.linspace(depth_first_combined[valid_mask_6].min(), depth_first_combined[valid_mask_6].max(), 100)
                ax6.plot(x_line_6, p_6(x_line_6), '--', color=subplot_colors[3], alpha=0.8, linewidth=2, zorder=2)
                

                ax6.text(0.95, 0.95, format_correlation_stats_text(corr_coef_6, p_value_6), 
                        transform=ax6.transAxes, fontsize=depth_first_stats_fontsize,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                        ha='right', va='top')
            

            ax6.set_xlabel("Depth-First Metric", 
                          fontsize=depth_first_label_fontsize, weight='bold')
            ax6.set_ylabel("Goal-Action\nCongruence", fontsize=depth_first_label_fontsize, weight='bold')
            ax6.set_title("D. Depth-First Metric vs Goal-Action Congruence", fontsize=depth_first_title_fontsize, weight='bold')
            ax6.grid(alpha=0.3)
            

            for label in ax6.get_xticklabels():
                label.set_weight('bold')
            for label in ax6.get_yticklabels():
                label.set_weight('bold')
            

            for label in ax6.get_xticklabels():
                label.set_fontsize(depth_first_tick_fontsize)
            for label in ax6.get_yticklabels():
                label.set_fontsize(depth_first_tick_fontsize)

            plt.tight_layout(pad=2.0, w_pad=8.0, h_pad=8.0)
            

            plt.savefig(self.figure_dir + f"/depth_first_analysis_{goal_type}_experiment_{self.experiment}.png", 
                       dpi=300, bbox_inches='tight')
            plt.show()
            

            fig3, ax7 = plt.subplots(1, 1, figsize=(8, 6))
            

            rt_increase_proportions = []
            subjects = df_with_outcome['subject_id'].unique()
            
            for subject in subjects:
                subject_data = df_with_outcome[df_with_outcome['subject_id'] == subject]
                

                goal_switches = subject_data[subject_data['switch_category'].isin([3, 4])]
                goal_stays = subject_data[subject_data['switch_category'].isin([0, 1, 2])]
                
                if len(goal_switches) > 0 and len(goal_stays) > 0 and 'goal_rt' in subject_data.columns:

                    mean_rt_switch = goal_switches['goal_rt'].mean()
                    mean_rt_stay = goal_stays['goal_rt'].mean()
                    

                    if mean_rt_stay > 0:
                        rt_increase_proportion = (mean_rt_switch - mean_rt_stay) / mean_rt_stay
                        rt_increase_proportions.append(rt_increase_proportion)
                    else:
                        rt_increase_proportions.append(np.nan)
                else:
                    rt_increase_proportions.append(np.nan)
            
            rt_increase_proportions = np.array(rt_increase_proportions)
            

            ax7.scatter(depth_first_combined, rt_increase_proportions, color='black', marker='x', alpha=0.7, s=60, zorder=3)
            

            valid_mask_rt = ~(np.isnan(depth_first_combined) | np.isnan(rt_increase_proportions))
            if np.sum(valid_mask_rt) > 1:
                corr_coef_rt, p_value_rt = pearsonr(depth_first_combined[valid_mask_rt], rt_increase_proportions[valid_mask_rt])
                

                z_rt = np.polyfit(depth_first_combined[valid_mask_rt], rt_increase_proportions[valid_mask_rt], 1)
                p_rt = np.poly1d(z_rt)
                x_line_rt = np.linspace(depth_first_combined[valid_mask_rt].min(), depth_first_combined[valid_mask_rt].max(), 100)
                ax7.plot(x_line_rt, p_rt(x_line_rt), 'k--', alpha=0.8, linewidth=2, zorder=2)
                

                ax7.text(0.95, 0.95, format_correlation_stats_text(corr_coef_rt, p_value_rt), 
                        transform=ax7.transAxes, fontsize=depth_first_stats_fontsize,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                        ha='right', va='top')
            

            ax7.set_xlabel("Depth-First Metric", 
                          fontsize=15, weight='bold')
            ax7.set_ylabel("Goal RT Increase Proportion\n(Switch RT - Stay RT) / Stay RT", 
                          fontsize=15, weight='bold')
            ax7.set_title("Depth-First Metric vs Goal RT Increase Proportion", fontsize=16, weight='bold')
            ax7.grid(alpha=0.3)
            

            for label in ax7.get_xticklabels():
                label.set_weight('bold')
            for label in ax7.get_yticklabels():
                label.set_weight('bold')

            for label in ax7.get_xticklabels():
                label.set_fontsize(14)
            for label in ax7.get_yticklabels():
                label.set_fontsize(14)
            
            plt.tight_layout()
            

            plt.savefig(self.figure_dir + f"/depth_first_vs_rt_increase_experiment_{self.experiment}.png", 
                       dpi=300, bbox_inches='tight')
            plt.show()
        

        print(f"\n{goal_type.capitalize()} switching characteristics summary:")
        
        if len(data_success) > 0:
            print(f"\nPrevious Action Outcome = Success:")
            print(f"Number of subjects: {len(data_success)}")
            means_success = np.mean(data_success, axis=0)
            print(f"Mean proportions by category:")
            for i, (label, mean) in enumerate(zip(labels, means_success)):
                print(f"  {label}: {mean:.3f}")
            

            if len(data_success) > 1:
                std_errors_success = np.std(data_success, axis=0) / np.sqrt(len(data_success))
                print(f"\nStandard errors by category:")
                for i, (label, se) in enumerate(zip(labels, std_errors_success)):
                    print(f"  {label}: {se:.3f}")
        
        if len(data_failure) > 0:
            print(f"\nPrevious Action Outcome = Failure:")
            print(f"Number of subjects: {len(data_failure)}")
            means_failure = np.mean(data_failure, axis=0)
            print(f"Mean proportions by category:")
            for i, (label, mean) in enumerate(zip(labels, means_failure)):
                print(f"  {label}: {mean:.3f}")
            

            if len(data_failure) > 1:
                std_errors_failure = np.std(data_failure, axis=0) / np.sqrt(len(data_failure))
                print(f"\nStandard errors by category:")
                for i, (label, se) in enumerate(zip(labels, std_errors_failure)):
                    print(f"  {label}: {se:.3f}")
        
        return data_success, data_failure, labels


if __name__ == "__main__":
    plot_measures = PlotMeasures(data_type="fmri", read_from_csv=True)


    plot_measures.plot_switching_characteristics(goal_type="goal")
    

