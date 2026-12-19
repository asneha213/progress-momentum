# Plot annotation helper: draw comparison bars and significance labels on supplied axes.
# Statistical testing belongs to the calling analysis.
import numpy as np


def draw_significant_bar_plots(ax, data_points, model_names, \
                               fit_values, std_values, p_values, \
                               ylabel, title, bar_width=0.2, bar_gap=0.15, colors=None):


    if not colors:
        colors = ['#add8e6', '#FAFAD2', '#90ee90', '#f08080']
    

    print("Colors received in plotting function:", colors)
    print("Number of colors:", len(colors), "Number of bars:", len(model_names))

    bars = ax.barh(model_names, fit_values,  color=colors, edgecolor='black', alpha=0.6, height=0.5)


    ax.xaxis.grid(True, linestyle='--', which='both', color='gray', alpha=0.7)


    ax.set_title(title, fontsize=17, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=16)
    

    for tick in ax.get_yticklabels():
        tick.set_fontweight('bold')

    ax.set_xlim(min(fit_values) * 0.96, max(fit_values) * 1.04)


    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    def get_significance_str(p_value):
        num_asterisks = int(-np.log10(p_value))
        if num_asterisks < 1:
            significance_str = 'ns'
        elif num_asterisks > 3:
            num_asterisks = 3
            significance_str = '*' * num_asterisks
        else:
            significance_str = '*' * num_asterisks
        return significance_str

    sig_strs = [get_significance_str(p) for p in p_values]


    def add_significance_marker(ax: object, bar1: object, bar2: object, text: object, x_offset: object = 0.54, bar_height: object = 0.2) -> object:
        if text == 'ns':
            return
        y1, y2 = bar1.get_y() + bar1.get_height() / 2, bar2.get_y() + bar2.get_height() / 2
        x = max(bar1.get_width(), bar2.get_width()) + x_offset
        w = x / 250
        ax.plot([x, x + w, x + w, x], [y1, y1, y2, y2], lw=1.5, color='black')
        ax.text(x + w, (y1 + y2) / 2, text, ha='left', va='center', color='black', fontweight='bold')


    print("Significance markers:", sig_strs)
