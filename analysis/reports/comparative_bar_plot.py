# Shared plotting layer for grouped behavioral comparisons and parameter/measure correlations.
# Callers supply the analysis data and labels.
from matplotlib import pyplot as plt
import numpy as np

import seaborn as sns


def plot_comparative_bar_plot(ax, data, mean_values, std_dev_values, \
                              conditions, models, title, \
                              ylabel, ylim, x_pos=None, \
                              colors=None, bar_width=0.2,\
                              draw_data=True, legend=True,\
                              label_font=16, tick_font=12, \
                            legend_font=14, title_font=14):


    num_conditions = len(conditions)
    num_models = len(models)


    if not x_pos:
        x_pos = np.arange(num_conditions)
    else:
        x_pos = np.array(x_pos)


    if not colors:
        colors = ['#1f77b4', "red", '#2ca02c', '#808080']


    for i in range(num_models):

        pos = x_pos + (i * bar_width)

        if draw_data:
            for k in range(len(data[i])):
                ax.plot(pos + np.random.normal(0, 0.01, len(pos)) , \
                        data[i][k] + np.random.normal(0, np.min(data[i][k])/100, len(pos)), \
                        color=colors[i], marker='o', linestyle='None', markersize=1)


        ax.bar(pos, mean_values[i], bar_width, yerr=std_dev_values[i], capsize=4, label=models[i], color=colors[i],
               edgecolor='black', alpha=0.5)


    ax.set_xticks(x_pos + (bar_width * (num_models - 1)) / 2)
    ax.set_xticklabels(conditions, fontsize=tick_font)


    ax.set_ylabel(ylabel, fontsize=label_font)


    if legend:
        ax.legend(fontsize=legend_font, loc='upper right')


    ax.set_ylim(ylim)


    ax.tick_params(axis='both', which='major', labelsize=tick_font)


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


    ax.tick_params(axis='y', which='both', length=0)


    ax.grid(axis='y', linestyle='--', alpha=0.5)


    title_box_props = dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.5)

    ax.annotate(title, xy=(0.5, 1.05), xycoords='axes fraction',
                    fontsize=title_font, ha='center', fontweight='bold')


def plot_correlation_param_measure(ax, x, y, p_val, xlabel, ylabel, title):


    corr = pg.corr(x, y)['r'].to_numpy()[0]

    print(pg.corr(x, y)['p-val'])


    sns.scatterplot(x=x, y=y, color='blue', ax=ax)


    sns.regplot(x=x, y=y, scatter=False, color='red', label=f'r={corr:.2f}, p={p_val}', ax=ax)


    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)

    ax.legend(fontsize=11)


    title_box_props = dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.5)

    ax.annotate(title, xy=(0.5, 1.05), xycoords='axes fraction',
                fontsize=11, ha='center', bbox=title_box_props)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_correlation_param_measure(ax)
