# Behavioral model-comparison utilities: aggregate saved fits and produce comparison statistics
# and plots. Keep the cohort and data_type consistent with the parameter files being loaded.
import os
import pickle
import re
import sys

from src.datautils import *
sys.path.append(os.path.join(os.path.dirname(__file__), "reports"))
from significance_bar_plot import draw_significant_bar_plots

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

try:
    import pingouin as pg
except ModuleNotFoundError:
    pg = None


def paired_ttest_pvalue(x, y):
    if pg is not None:
        return pg.ttest(x, y, paired=True)['p-val'].iloc[0]
    from scipy import stats
    return stats.ttest_rel(x, y, nan_policy="omit").pvalue


class ModelComparisons:

    def __init__(self, experiment, data_type, save_dict=False, likelihood_type=None):
        self.experiment = experiment
        self.data_type = data_type
        self.save_dict = save_dict
        self.likelihood_type = likelihood_type
        if self.data_type == 'online':
            self.experiment_name = 'H2'
        elif self.data_type == 'fmri':
            self.experiment_name = 'H1'

    def get_model_BIC(self, model_name, AIC=False):
        print(model_name)
        bics = []
        lls = []

        subjects = []

        details = get_experiment_trial_details(experiment=0)
        num_samples = details['num_samples']


        if self.data_type == 'online':
            subject_ids = list(set(ACTIVE_SUBJECT_IDS_ONLINE) )
            results_path = MODEL_RESULTS_ONLINE
        elif self.data_type == 'fmri':
            subject_ids = ACTIVE_SUBJECT_IDS
            results_path = MODEL_RESULTS

        for subject_id in subject_ids:

            subject_path = results_path + model_name + "_" + str(self.experiment) + "/" + str(subject_id) + ".pkl"

            try:
                with open(subject_path, "rb") as f:
                    model_fits = pickle.load(f)
            except:
                continue
            likelihood_dict = model_fits['likelihood_breakdown']
            params = list(model_fits['params'].values())
            if self.likelihood_type == 'goal':
                ll = likelihood_dict['goal_loglikelihood']
            elif self.likelihood_type == 'subgoal':
                ll = likelihood_dict['subgoal_loglikelihood']
            elif self.likelihood_type == 'total':
                ll = likelihood_dict['total_loglikelihood']
            else:
                ll = model_fits['fits']


            if not AIC:
                bic = 2 * ll + (len(params))  * np.log(num_samples)
            else:
                bic = 2 * ll + 2 * (len(params))

            
            bics.append(bic)
            lls.append(ll)
            subjects.append(subject_id)
                
        return np.array(bics), np.array(lls), np.array(subjects)

    def get_model_cv_scores(self, model_name):
        """
        Load mean cross-validation score per subject for a model.
        Looks in model_results/{model_name}_{experiment}/cv/ for pkl files.
        Supports cv_{subject_id}.pkl and cv_{subject_id}_seed_{seed}.pkl.
        For each subject, averages across all available seed files.
        Returns (cv_scores_array, subjects_array) or (None, None) if no cv data.
        """
        if self.data_type == 'online':
            subject_ids = list(set(ACTIVE_SUBJECT_IDS_ONLINE))
            results_path = MODEL_RESULTS_ONLINE
        else:
            subject_ids = ACTIVE_SUBJECT_IDS
            results_path = MODEL_RESULTS

        cv_dir = results_path + model_name + "_" + str(self.experiment) + "/cv/"
        if not os.path.isdir(cv_dir):
            return None, None


        pattern = re.compile(r"^cv_(\d+)(?:_seed_\d+)?\.pkl$")
        by_subject = {}
        for fname in os.listdir(cv_dir):
            if not fname.endswith(".pkl"):
                continue
            m = pattern.match(fname)
            if m is None:
                continue
            sid = int(m.group(1))
            path = os.path.join(cv_dir, fname)
            try:
                with open(path, "rb") as f:
                    arr = pickle.load(f)
                arr = np.atleast_1d(arr)
                by_subject.setdefault(sid, []).append(np.mean(arr))
            except Exception:
                continue

        if not by_subject:
            return None, None


        cv_list = []
        subj_list = []
        for sid in subject_ids:
            if sid in by_subject:
                cv_list.append(np.mean(by_subject[sid]))
                subj_list.append(sid)
        return np.array(cv_list), np.array(subj_list)


    def plot_all_models_comparison(self, ax=None, likelihood_type='total', metric='both'):
        """
        Compare models using information-criterion scores.
        
        Parameters
        ----------
        ax : matplotlib axes, optional
            Axes to plot on. If None, creates a new figure with subplots.
        likelihood_type : str, optional
            Type of likelihood to use ('total', 'goal', 'subgoal')
        metric : str, optional
            Which metric to plot: 'both', 'aic', or 'bic'.
        """
        metric = metric.lower()
        if metric not in ["both", "aic", "bic"]:
            raise ValueError("metric must be one of: 'both', 'aic', 'bic'")

        if ax is None:
            if metric == "both":
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            else:
                fig, ax_single = plt.subplots(1, 1, figsize=(8.2, 6))
                ax1 = ax_single if metric == "aic" else None
                ax2 = ax_single if metric == "bic" else None
            show = True
        else:
            if metric == "both":
                ax_tuple = ax if isinstance(ax, (list, tuple)) else (ax, None)
                ax1 = ax_tuple[0] if len(ax_tuple) > 0 else None
                ax2 = ax_tuple[1] if len(ax_tuple) > 1 else None
            else:
                ax1 = ax if metric == "aic" else None
                ax2 = ax if metric == "bic" else None
            show = False
            

        original_likelihood_type = self.likelihood_type
        self.likelihood_type = likelihood_type
        

        model_names = [
            'momentum_learn_alt_goal',
            'momentum', 
            'momentum_with_pros_subgoal',
            'momentum_with_pers_subgoal',
            'prospective',
            'td_persistence',

            'retrospective',
            'progress',


        ]
        
        model_display_names = {
            'momentum_learn_alt_goal': 'TD-momentum-alt-goal(G,SG)',
            'momentum': 'TD-momentum(G,SG)',
            'momentum_with_pros_subgoal': 'TD-momentum(G)-Prospective(SG)',
            'momentum_with_pers_subgoal': 'TD-momentum(G)-Persistence(SG)', 
            'prospective': 'Prospective(G,SG)',
            'prospective_exp': 'ProspectiveExp(G,SG)',
            'td_persistence': 'TD-persistence(G,SG)',
            'retrospective': 'Retrospective(G,SG)',
            'progress': 'Progress(G,SG)',
            'resources': 'Resources(G,SG)',
        }
        

        aic_scores = {}
        bic_scores = {}
        cv_scores = {}
        all_subjects = None
        
        for model_name in model_names:
            try:
                display_name = model_display_names[model_name]

                aic_vals = None
                bic_vals = None
                subjects = None
                if metric in ["both", "aic"]:
                    aic_vals, _, subjects = self.get_model_BIC(model_name, AIC=True)
                    aic_scores[display_name] = aic_vals
                if metric in ["both", "bic"]:
                    bic_vals, _, bic_subjects = self.get_model_BIC(model_name, AIC=False)
                    bic_scores[display_name] = bic_vals
                    if subjects is None:
                        subjects = bic_subjects
                
                if all_subjects is None:
                    all_subjects = subjects
                

                cv_vals, cv_subjects = self.get_model_cv_scores(model_name)
                if cv_vals is not None and len(cv_vals) > 0:
                    cv_scores[display_name] = cv_vals
                
                print(
                    model_name,
                    (np.mean(aic_vals) if aic_vals is not None else None),
                    (np.mean(bic_vals) if bic_vals is not None else None),
                    (len(subjects) if subjects is not None else None),
                    (np.mean(cv_vals) if cv_vals is not None else None),
                )
                    
            except Exception as e:
                print(f"Warning: Could not load model {model_name}: {e}")
                continue
        

        self.likelihood_type = original_likelihood_type

        if likelihood_type == 'total':
            likelihood_type = 'aggregate'
        

        color_source_scores = bic_scores if metric == "bic" else aic_scores
        model_mean_score = {
            model: np.mean(scores) for model, scores in color_source_scores.items()
        }
        

        model_colors = {
            'TD-momentum-alt-goal(G,SG)': '#FFFFFF',
            'Prospective(G,SG)': '#000000',
        }
        

        other_models = [m for m in model_mean_score.keys()
                       if m not in ['TD-momentum-alt-goal(G,SG)', 'Prospective(G,SG)']]
        
        if len(other_models) > 0:
            other_scores = [model_mean_score[m] for m in other_models]
            min_score = min(other_scores)
            max_score = max(other_scores)
            

            for model in other_models:
                if max_score > min_score:
                    normalized = (model_mean_score[model] - min_score) / (max_score - min_score)
                else:
                    normalized = 0.5
                

                gray_value = int(224 - (normalized * 184))
                hex_color = f'#{gray_value:02x}{gray_value:02x}{gray_value:02x}'
                model_colors[model] = hex_color
        

        if ax1 is not None:
            self._plot_sorted_model_scores(ax1, aic_scores, model_colors,
                                         f"AIC Metric ({likelihood_type} likelihood)",
                                         "AIC", sort_higher_is_worse=True)
        

        if ax2 is not None:
            self._plot_sorted_model_scores(ax2, bic_scores, model_colors,
                                         f"BIC Metric ({likelihood_type} likelihood)",
                                         "BIC", sort_higher_is_worse=True)
        

        if show:
            plt.tight_layout()
            plt.savefig(FIGURES_FMRI + f"all_models_comparison_{self.experiment_name}_{likelihood_type}.png",
                       dpi=300, bbox_inches='tight')
            plt.show()
            
        return aic_scores, bic_scores, cv_scores
    
    def _plot_sorted_model_scores(self, ax, scores_dict, model_colors, title, score_type, sort_higher_is_worse=True):
        """
        Helper method to plot sorted model scores with significance bars.
        
        Parameters
        ----------
        ax : matplotlib axes
            Axes to plot on
        scores_dict : dict
            Dictionary with model names as keys and score arrays as values
        model_colors : dict
            Dictionary mapping model names to colors
        title : str
            Plot title
        score_type : str
            Type of score ('AIC', 'BIC', or 'CV')
        sort_higher_is_worse : bool
            If True (AIC/BIC), sort so worst (highest) is left. If False (CV), sort so worst (lowest) is left.
        """

        model_means = {model: np.sum(scores) for model, scores in scores_dict.items()}
        sorted_models = sorted(model_means.items(), key=lambda x: x[1], reverse=sort_higher_is_worse)
        
        models = [item[0] for item in sorted_models]
        mean_scores = [item[1] for item in sorted_models]
        

        std_scores = [np.std(scores_dict[model]) / np.sqrt(len(scores_dict[model])) 
                     for model in models]
        

        colors = [model_colors.get(model, '#cccccc') for model in models]
        

        pvals = []
        for i in range(len(models)-1):
            model1_data = scores_dict[models[i]]
            model2_data = scores_dict[models[i+1]]
            try:
                pval = paired_ttest_pvalue(model1_data, model2_data)
            except Exception:
                pval = np.nan
            pvals.append(pval)
        

        ordered_data = {model.lower().replace('-', '_'): scores_dict[model] for model in models}
        
        print(f"\n{score_type} Model Rankings (worst to best):")
        for i, (model, score) in enumerate(zip(models, mean_scores)):
            print(f"{i+1}. {model}: {score:.2f} ± {std_scores[i]:.2f}")
        
        print(f"\nConsecutive p-values: {pvals}")
        

        draw_significant_bar_plots(ax, ordered_data, models, mean_scores, std_scores, 
                                 pvals, score_type, title, colors=colors)

    def plot_comprehensive_model_comparison(self):
        """
        Create a comprehensive comparison plot showing all 6 models using total likelihood only.
        Shows only BIC.
        """
        fig, ax = plt.subplots(1, 1, figsize=(8.2, 6))
        
        print(f"\nProcessing total likelihood comparison...")
        self.plot_all_models_comparison(
            ax=ax,
            likelihood_type=self.likelihood_type,
            metric="bic",
        )
        
        plt.tight_layout()
        

        filename = f"all_models_comparison_{self.experiment_name}_total_only_BIC.png"
        plt.savefig(FIGURES_FMRI + filename, dpi=300, bbox_inches='tight')
        print(f"\nSaved model comparison plot: {filename}")
        plt.show()
        
        return fig


if __name__ == "__main__":

    model_comparisons = ModelComparisons(experiment=0, data_type='fmri', save_dict=False, likelihood_type='total')
    

    model_comparisons.plot_comprehensive_model_comparison()
    

