# Behavioral model comparison plots: read saved participant fits and summarize their relative
# support. Parameter fitting happens separately in fit_behavior.py.
import matplotlib.pyplot as plt

from src.models import *
from src.datautils import *
from src.measures import *
from src.run_model import get_aggregate_model_measures, get_aggregate_measure
from reports import *
from src import *

from matplotlib.gridspec import GridSpec
import textwrap


plt.rcParams.update({'font.size': 18})


import pickle
import  seaborn as sns


class PlotBehaviorModels:
    def __init__(self, measure_name):
        self.measure_name = measure_name

    def plot_parameters(self, measures, model_name=None):
        if model_name is None:
            title = "Humans"
        else:
            title = model_name
        if self.measure_name == "optimal_goal":
            conditions = ['SH-H', 'OB-H', 'HO-H', 'SH-L', 'OB-L', 'HO-L']
            models = ['Spaceship', 'Observatory', 'House']
            ylabel = "Probability of selection"
            ylim = [0, 0.7]
            data = [measures[:, 0], measures[:, 1], measures[:, 2]]
            mean_values = [np.nanmean(measures[:, 0], axis=0), np.nanmean(measures[:, 1], axis=0),
                           np.nanmean(measures[:, 2], axis=0)]
            std_values = np.array([np.nanstd(measures[:, 0], axis=0), np.nanstd(measures[:, 1], axis=0),
                                   np.nanstd(measures[:, 2], axis=0)]) / np.sqrt(len(ACTIVE_SUBJECT_IDS))
        elif self.measure_name == "retro_valuation_factor":
            conditions = ['SH-H', 'OB-H', 'HO-H', 'SH-L', 'OB-L', 'HO-L']
            models = ['Most progress', 'Most abundant', 'other']
            ylabel = "Probability of selection"
            ylim = [0, 0.7]
            data = [measures[:, 0], measures[:, 1], measures[:, 2]]
            mean_values = [np.nanmean(measures[:, 0], axis=0), np.nanmean(measures[:, 1], axis=0),
                           np.nanmean(measures[:, 2], axis=0)]
            std_values = np.array([np.nanstd(measures[:, 0], axis=0), np.nanstd(measures[:, 1], axis=0),
                                   np.nanstd(measures[:, 2], axis=0)]) / np.sqrt(len(ACTIVE_SUBJECT_IDS))
        elif self.measure_name == "optimal_subgoal":
            conditions = ['SH-H', 'OB-H', 'HO-H', 'SH-L', 'OB-L', 'HO-L']
            models = ['Glass', 'Concrete', 'Metal', 'Stone']
            ylabel = "Probability of selection"
            ylim = [0, 0.7]
            data = [measures[:, 0], measures[:, 1], measures[:, 2], measures[:, 3]]
            mean_values = [np.nanmean(measures[:,0], axis=0), np.nanmean(measures[:,1], axis=0), \
                           np.nanmean(measures[:,2], axis=0), np.nanmean(measures[:,3], axis=0)]
            std_values = np.array([np.nanstd(measures[:,0], axis=0), np.nanstd(measures[:,1], axis=0), \
                                   np.nanstd(measures[:,2], axis=0), np.nanstd(measures[:,3], axis=0)]) / np.sqrt(len(ACTIVE_SUBJECT_IDS))

        elif self.measure_name == "subgoal_selection_in_relation_to_subgoal_progress":
            conditions = ['0', '0.33', '0.67']
            models = ['SH-Low', 'SH-High', 'OB-Low', 'OB-High' , 'HO-Low', 'HO-High']
            ylabel = "Probability of selection"
            ylim = [0, 0.7]
            data = [measures[:, 0], measures[:, 1], measures[:, 2], measures[:, 3], measures[:, 4], measures[:, 5]]
            mean_values = [np.nanmean(measures[:,0], axis=0), np.nanmean(measures[:,1], axis=0), \
                           np.nanmean(measures[:,2], axis=0), np.nanmean(measures[:,3], axis=0), 
                            np.nanmean(measures[:,4], axis=0), np.nanmean(measures[:,5], axis=0)]
            std_values = np.array([np.nanstd(measures[:,0], axis=0), np.nanstd(measures[:,1], axis=0), \
                                   np.nanstd(measures[:,2], axis=0), np.nanstd(measures[:,3], axis=0),
                                      np.nanstd(measures[:,4], axis=0), np.nanstd(measures[:,5], axis=0)]) / np.sqrt(len(ACTIVE_SUBJECT_IDS))   

        if model_name == "momentum":
            title = "TD-momentum"
        elif model_name == "prospective":
            title = "Prospective"
        elif model_name == "td_persistence":
            title = "TD-persistence"
        elif model_name == None:
            title = "Participants"

        return {
            "conditions": conditions,
            "models": models,
            "ylabel": ylabel,
            "ylim": ylim,
            "title": title,
            "data": data,
            "mean_values": mean_values,
            "std_values": std_values
        }


    def plot_measure_bar_plot(self, ax, measures, model_name=None):
        plot_params = self.plot_parameters(measures, model_name)

        conditions = plot_params["conditions"]
        models = plot_params["models"]
        ylabel = plot_params["ylabel"]
        ylim = plot_params["ylim"]
        title = plot_params["title"]
        data = plot_params["data"]
        mean_values = plot_params["mean_values"]
        std_values = plot_params["std_values"]

        if model_name is not None:
            legend = False
        else:
            legend = True
        plot_comparative_bar_plot(ax, data, mean_values, std_values, conditions, models, title, ylabel, ylim,
                                  bar_width=0.19, legend=legend)


    def plot_measure_conditions(self, cache=False):

        fig = plt.figure(figsize=(17, 5))

        gs = GridSpec(1, 4, figure=fig)

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
        ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)
        ax4 = fig.add_subplot(gs[0, 3], sharey=ax1)

        measures = get_aggregate_measure(experiment=0, measure_name=self.measure_name, cache=cache)
        self.plot_measure_bar_plot(ax1, measures, model_name=None)


        measures = get_aggregate_model_measures(experiment=0, model_name="momentum_learn_alt_goal", measure_name=self.measure_name, cache=cache)
        self.plot_measure_bar_plot(ax2, measures, model_name="momentum")

        measures = get_aggregate_model_measures(experiment=0, model_name="prospective", measure_name=self.measure_name, cache=cache)
        self.plot_measure_bar_plot(ax3, measures, model_name="prospective")

        measures = get_aggregate_model_measures(experiment=0, model_name="td_persistence", measure_name=self.measure_name, cache=cache)
        self.plot_measure_bar_plot(ax4, measures, model_name="td_persistence")


        plt.tight_layout()
        plt.savefig("figures/" + self.measure_name + "_compare.png")
        plt.show()

    def plot_switch_char(self, ax, measures):

        data = measures


        means = np.mean(data, axis=0)


        x = np.arange(1, data.shape[1] + 1)


        for subject_data in data:
            ax.plot(x, subject_data, color='gray', alpha=0.5, linewidth=1, zorder=1)
            ax.scatter(x, subject_data, color='blue', alpha=0.6, s=10, zorder=2)


        ax.scatter(x, means, color='red', label='Mean', zorder=5, s=50)
        ax.plot(x, means, color='red', linestyle='--', linewidth=1.5, label='Mean Line', zorder=4)


        ax.grid(axis='y', linestyle='--', alpha=0.6)
        ax.set_ylim(0, 220)
        x = np.arange(1, measures.shape[1] + 1)
        ax.set_xticks(x, [1, 2, 3, 4], rotation=0, ha="center", fontsize=11)


    def plot_switch_char_models(self, cache=False):
        fig = plt.figure(figsize=(18, 5))

        gs = GridSpec(1, 4, width_ratios=[1.2, 1, 1, 1])

        axs = [plt.subplot(gs[0]), plt.subplot(gs[1]), plt.subplot(gs[2]), plt.subplot(gs[3])]

        measures = get_aggregate_measure(experiment=0, measure_name=self.measure_name, cache=cache)
        self.plot_switch_char(axs[0], measures)

        axs[0].set_title("Participants", fontsize=15)
        axs[0].set_ylabel("Number of instances", fontsize=14)
        labels = ["Staying with the subgoal (1)", "Switching to subgoal of the same goal (2)", \
                  "Switching to subgoal of relevant alternative goal (3)", "Switching to subgoal of irrelevant alternative goal (4)"]
        wrapped_labels = [textwrap.fill(label, width=15) for label in labels]
        x = np.arange(1, measures.shape[1] + 1)
        axs[0].set_xticks(x, wrapped_labels, rotation=0, ha="center", fontsize=11)

        measures_mom = get_aggregate_model_measures(experiment=0, model_name="momentum_learn_alt_goal", measure_name=self.measure_name, cache=cache)
        self.plot_switch_char(axs[1], measures_mom)
        axs[1].set_title("Momentum", fontsize=15)

        measures_pro = get_aggregate_model_measures(experiment=0, model_name="prospective", measure_name=self.measure_name, cache=cache)
        self.plot_switch_char(axs[2], measures_pro)
        axs[2].set_title("Prospective", fontsize=15)

        measures_td = get_aggregate_model_measures(experiment=0, model_name="td_persistence", measure_name=self.measure_name, cache=cache)
        self.plot_switch_char(axs[3], measures_td)
        axs[3].set_title("TD Persistence", fontsize=15)


        plt.tight_layout()


        plt.show()


    def plot_measure(self, cache=False):
        if self.measure_name == "optimal_goal":
            self.plot_measure_conditions(cache=cache)
        elif self.measure_name == "optimal_subgoal":
            self.plot_measure_conditions(cache=cache)
        elif self.measure_name == "characterize_subgoal_switches":
            self.plot_switch_char_models(cache=cache)
        elif self.measure_name == "retro_valuation_factor":
            self.plot_measure_conditions(cache=cache)
        elif self.measure_name == "goal_selection_in_relation_to_goal_progress":
            self.plot_measure_conditions(cache=cache)


if __name__ == "__main__":

    plot = PlotBehaviorModels("characterize_subgoal_switches")


    plot.plot_measure(cache=False)
