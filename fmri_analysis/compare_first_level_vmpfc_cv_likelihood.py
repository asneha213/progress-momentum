#!/usr/bin/env python
# Shared ROI/design and prediction utilities. The standalone analysis scores held-out Gaussian
# predictions; these predictive scores are not SPM Bayesian model evidence.
"""Leave-one-run-out prediction of a common raw ROI BOLD response.
Each candidate uses one value regressor plus identical motion/drift nuisance features.
All encoding coefficients and variance estimates are learned on training runs.
Scores are Gaussian predictive scores (working iid errors), not Bayesian evidence.
Non-steady-state volumes are omitted consistently from predictive scoring.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nilearn.maskers import NiftiMasker
from scipy import stats

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE / "../analysis"
sys.path.append(str(HERE))
sys.path.append(str(ANALYSIS_DIR))
sys.path.append(str(HERE / "../analysis/src"))
sys.path.append(str(HERE / "../analysis/reports"))

from fir_utils import get_roi_mask
from fmri_datautils import ACTIVE_PREPROCESSED, FMRI_OUTPUTS
from input_data import InputSubject, run_string
from significance_bar_plot import draw_significant_bar_plots


DEFAULT_MODELS = [
    "momentum_learn_alt_goal",
    "momentum",
    "momentum_with_pros_subgoal",
    "momentum_with_pers_subgoal",
    "prospective",
    "td_persistence",
    "retrospective",
    "progress",
]

MODEL_DISPLAY_NAMES = {
    "momentum_learn_alt_goal": "TD-momentum-alt-goal(G,SG)",
    "momentum": "TD-momentum(G,SG)",
    "momentum_with_pros_subgoal": "TD-momentum(G)-Prospective(SG)",
    "momentum_with_pers_subgoal": "TD-momentum(G)-Persistence(SG)",
    "prospective": "Prospective(G,SG)",
    "td_persistence": "TD-persistence(G,SG)",
    "retrospective": "Retrospective(G,SG)",
    "progress": "Progress(G,SG)",
}

MODEL_DISPLAY_NAMES_WRAPPED = {
    "momentum_learn_alt_goal": "TD-momentum-alt-goal\n(G,SG)",
    "momentum": "TD-momentum\n(G,SG)",
    "momentum_with_pros_subgoal": "TD-momentum(G)\nProspective(SG)",
    "momentum_with_pers_subgoal": "TD-momentum(G)\nPersistence(SG)",
    "prospective": "Prospective\n(G,SG)",
    "td_persistence": "TD-persistence\n(G,SG)",
    "retrospective": "Retrospective\n(G,SG)",
    "progress": "Progress\n(G,SG)",
}

DEFAULT_EVENT_PREFIX = (
    "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance_progress"
)

EPOCH_LABELS = ["goal", "action", "outcome"]
FIGURES_FMRI = Path(
    "/Users/hypatia/Caltech/goal-switching-fmri/"
    "papers/hierarchical-goal-selection/GoalSwitching-FMRI/figures"
)


def number_label(value):
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return str(value).replace(".", "p")


def event_name_for_model(model_name, event_prefix=DEFAULT_EVENT_PREFIX):
    return f"{event_prefix}_{model_name}"


def target_column_name(target_regressor, epoch_label):
    if epoch_label == "all":
        raise ValueError("A target regressor requires a specific epoch, not 'all'.")
    return f"{target_regressor}_at_{epoch_label}_onset_time"


def target_regressor_for_model(model_name, target_regressor):
    return target_regressor


def zscore_within_run(values):
    values = np.asarray(values, dtype=float)
    mean = np.nanmean(values)
    sd = np.nanstd(values, ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return values - mean
    return (values - mean) / sd


def is_nuisance_column(column):
    lower = column.lower()
    return (
        lower == "constant"
        or lower.startswith("drift")
        or lower.startswith("cosine")
        or lower.startswith("session_")
        or lower.startswith("motion_")
        or "_motion_" in lower
    )


def gaussian_log_likelihood(y, y_hat, sigma2):
    sigma2 = max(float(sigma2), 1e-8)
    resid = y - y_hat
    return float(np.sum(-0.5 * (np.log(2 * np.pi * sigma2) + (resid**2 / sigma2))))


def residualize_against_controls(values, controls):
    values = np.asarray(values, dtype=float)
    if controls.size == 0:
        return values
    controls = np.asarray(controls, dtype=float)
    beta = np.linalg.lstsq(controls, values, rcond=None)[0]
    return values - controls @ beta


# Apply training-set moments to both partitions to avoid using held-out data for scaling.
def zscore_train_test(x_train, x_test):
    mean = np.nanmean(x_train, axis=0)
    sd = np.nanstd(x_train, axis=0, ddof=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    return (x_train - mean) / sd, (x_test - mean) / sd


def extract_vmpfc_mean(subject_id, run, space, roi_name, roi_radius):
    img = InputSubject(subject_id).bold_img(run, space=space)
    roi_mask = get_roi_mask(roi_name, reference_img=img, central_vmpfc_radius=roi_radius)
    masker = NiftiMasker(mask_img=roi_mask, standardize=False)
    values = masker.fit_transform(img)
    if values.shape[1] == 0:
        raise ValueError(f"{roi_name} ROI has zero voxels for subject {subject_id}, run {run}")
    return np.mean(values, axis=1), int(values.shape[1])


class VmpfcRunCache:
    def __init__(self, space, roi_name, roi_radius, cache_dir=None):
        self.space = space
        self.roi_name = roi_name
        self.roi_radius = roi_radius
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def cache_path(self, subject_id, run):
        if self.cache_dir is None:
            return None
        radius = number_label(self.roi_radius)
        return self.cache_dir / f"raw-v2_sub-{subject_id:03d}_run-{run}_{self.space}_{self.roi_name}_radius-{radius}.npz"

    def get(self, subject_id, run):
        key = (subject_id, run, self.space, self.roi_name, self.roi_radius)
        if key not in self._cache:
            cache_path = self.cache_path(subject_id, run)
            if cache_path is not None and cache_path.exists():
                cached = np.load(cache_path)
                self._cache[key] = (cached["y"], int(cached["n_voxels"]))
            else:
                y, n_voxels = extract_vmpfc_mean(
                    subject_id,
                    run,
                    self.space,
                    self.roi_name,
                    self.roi_radius,
                )
                self._cache[key] = (y, n_voxels)
                if cache_path is not None:
                    np.savez_compressed(cache_path, y=y, n_voxels=n_voxels)
        return self._cache[key]


def first_level_run_paths(subject_id, run, event_name, smoothing):
    sub_str, run_str = run_string(subject_id, run)
    run_dir = Path(FMRI_OUTPUTS) / event_name / sub_str
    return {
        "design": run_dir / f"{run_str}_design_matrix.csv",
        "glm": run_dir / f"{run_str}_fwhm-{smoothing}_glm.pkl",
    }


def load_saved_design_matrix(subject_id, run, event_name, smoothing, require_glm=False):
    paths = first_level_run_paths(subject_id, run, event_name, smoothing)
    if not paths["design"].exists():
        raise FileNotFoundError(
            f"Missing saved design matrix: {paths['design']}. "
            "Run first_level.py for independent run GLMs first."
        )
    if require_glm and not paths["glm"].exists():
        raise FileNotFoundError(f"Missing saved first-level GLM: {paths['glm']}")
    return pd.read_csv(paths["design"], index_col=0)


class DesignMatrixCache:
    def __init__(self, smoothing, require_glm=False):
        self.smoothing = smoothing
        self.require_glm = require_glm
        self._cache = {}

    def get(self, subject_id, run, event_name):
        key = (subject_id, run, event_name, self.smoothing, self.require_glm)
        if key not in self._cache:
            self._cache[key] = load_saved_design_matrix(
                subject_id,
                run,
                event_name,
                smoothing=self.smoothing,
                require_glm=self.require_glm,
            )
        return self._cache[key]


def build_run_data(
    subject_id,
    run,
    event_name,
    epoch_label,
    target_regressor,
    neural_cache,
    design_cache,
):
    design = design_cache.get(subject_id, run, event_name)
    y, n_voxels = neural_cache.get(subject_id, run)
    if len(design) != len(y):
        raise ValueError(
            f"Design/BOLD length mismatch for subject {subject_id}, run {run}, "
            f"event {event_name}: {len(design)} vs {len(y)}"
        )

    nuisance_cols = [col for col in design.columns if is_nuisance_column(col)]
    task_cols = [col for col in design.columns if col not in nuisance_cols]
    target_col = target_column_name(target_regressor, epoch_label)
    if target_col not in task_cols:
        matching = [col for col in task_cols if target_regressor in col]
        raise ValueError(
            f"Target regressor '{target_col}' not found. "
            f"Available matching columns include: {matching[:12]}"
        )


    control_cols = sorted(c for c in nuisance_cols if c != 'constant' and 'non_steady_state' not in c)
    if not any('motion_' in c for c in control_cols):
        raise ValueError('Motion-adjusted designs required')
    controls = design[control_cols].to_numpy(dtype=float)
    target_cols = [target_col]
    task_res = np.column_stack([design[target_col].to_numpy(float), controls])
    kept_cols = target_cols + control_cols
    y_res = np.asarray(y,float)
    spikes = [c for c in nuisance_cols if 'non_steady_state' in c]
    keep = ~(design[spikes].to_numpy() > 0).any(axis=1) if spikes else np.ones(len(y_res),dtype=bool)
    task_res, y_res, controls = task_res[keep], y_res[keep], controls[keep]

    key = (subject_id, run)
    if not hasattr(neural_cache, '_comparison_controls'): neural_cache._comparison_controls = {}
    previous = neural_cache._comparison_controls.setdefault(key, (control_cols, controls.copy(), y_res.copy()))
    if previous[0] != control_cols or not np.allclose(previous[1], controls) or not np.array_equal(previous[2], y_res):
        raise ValueError('Candidate models differ in nuisance design or response')

    return {
        "subject_id": subject_id,
        "run": run,
        "event_name": event_name,
        "epoch_label": epoch_label,
        "target_regressor": target_regressor,
        "x": task_res,
        "y": y_res,
        "task_cols": kept_cols,
        "n_voxels": n_voxels,
        "nuisance_cols": nuisance_cols,
        "control_cols": control_cols,
    }


def align_columns(run_data):

    target = run_data[0]['task_cols'][0]
    if any(d['task_cols'][0] != target for d in run_data): raise ValueError('Target columns differ')
    columns = [target] + sorted(set().union(*(set(d['task_cols'][1:]) for d in run_data)))
    aligned = []
    for data in run_data:
        out = dict(data)
        x = np.zeros((len(data['y']), len(columns)))
        for j,c in enumerate(data['task_cols']): x[:,columns.index(c)] = data['x'][:,j]
        out.update(x=x,task_cols=columns);aligned.append(out)
    return aligned


# Fit encoding coefficients on training runs and score their predictions on the held-out run.
def fit_predict_fold(run_data, heldout_run):
    train = [data for data in run_data if data["run"] != heldout_run]
    test = [data for data in run_data if data["run"] == heldout_run]
    if not train or not test:
        return None
    test = test[0]

    x_train = np.vstack([data["x"] for data in train])
    y_train = np.concatenate([data["y"] for data in train])
    x_test = test["x"]
    y_test = test["y"]

    x_train, x_test = zscore_train_test(x_train, x_test)
    x_train = np.column_stack([np.ones(len(x_train)), x_train])
    x_test = np.column_stack([np.ones(len(x_test)), x_test])

    beta_hat = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
    y_train_hat = x_train @ beta_hat
    y_test_hat = x_test @ beta_hat
    sigma2 = np.mean((y_train - y_train_hat) ** 2)
    ll = gaussian_log_likelihood(y_test, y_test_hat, sigma2)


    null_train = np.delete(x_train,1,axis=1)
    null_test = np.delete(x_test,1,axis=1)
    null_beta = np.linalg.lstsq(null_train,y_train,rcond=None)[0]
    null_train_hat = null_train @ null_beta
    null_test_hat = null_test @ null_beta
    null_sigma2 = np.mean((y_train-null_train_hat)**2)
    null_ll = gaussian_log_likelihood(y_test,null_test_hat,null_sigma2)
    ss_res = np.sum((y_test-y_test_hat)**2)
    ss_tot = np.sum((y_test-null_test_hat)**2)
    r2 = np.nan if ss_tot == 0 else 1-ss_res/ss_tot

    return {
        "heldout_run": heldout_run,
        "n_train_scans": int(len(y_train)),
        "n_test_scans": int(len(y_test)),
        "n_task_regressors": 1,
        "n_nuisance_regressors": int(x_train.shape[1]-2),
        "score_method": "raw_bold_train_only_target_plus_common_nuisance_v2",
        "train_sigma2": float(sigma2),
        "test_log_likelihood": float(ll),
        "test_null_log_likelihood": float(null_ll),
        "delta_log_likelihood_vs_null": float(ll - null_ll),
        "test_r2": float(r2),
    }


def cross_validate_subject_model(
    subject_id,
    model_name,
    runs,
    event_prefix,
    epoch_label,
    target_regressor,
    neural_cache,
    design_cache,
    allow_missing,
):
    event_name = event_name_for_model(model_name, event_prefix)
    model_target_regressor = target_regressor_for_model(model_name, target_regressor)
    run_data = []
    for run in runs:
        try:
            run_data.append(
                build_run_data(
                    subject_id,
                    run,
                    event_name,
                    epoch_label,
                    model_target_regressor,
                    neural_cache,
                    design_cache,
                )
            )
        except Exception as exc:
            if allow_missing:
                print(f"[skip] subject {subject_id} {model_name} run {run}: {exc}")
                continue
            raise
    if len(run_data) < 2:
        raise ValueError(f"Need at least two usable runs for subject {subject_id}, model {model_name}")

    run_data = align_columns(run_data)
    fold_rows = []
    for heldout_run in sorted(data["run"] for data in run_data):
        fold = fit_predict_fold(run_data, heldout_run)
        if fold is not None:
            fold_rows.append(fold)
    if not fold_rows:
        raise ValueError(f"No valid CV folds for subject {subject_id}, model {model_name}")

    fold_df = pd.DataFrame(fold_rows)
    fold_df.insert(0, "subject_id", subject_id)
    fold_df.insert(1, "model_name", model_name)
    fold_df.insert(2, "epoch_label", epoch_label)
    fold_df.insert(3, "target_regressor", model_target_regressor)
    fold_df.insert(4, "event_name", event_name)
    n_voxels = int(np.median([data["n_voxels"] for data in run_data]))

    summary = {
        "subject_id": subject_id,
        "model_name": model_name,
        "epoch_label": epoch_label,
        "target_regressor": model_target_regressor,
        "event_name": event_name,
        "n_runs": int(len(run_data)),
        "n_folds": int(len(fold_df)),
        "n_voxels": n_voxels,
        "n_task_regressors": int(fold_df["n_task_regressors"].median()),
        "cv_log_likelihood": float(fold_df["test_log_likelihood"].sum()),
        "cv_null_log_likelihood": float(fold_df["test_null_log_likelihood"].sum()),
        "cv_delta_log_likelihood_vs_null": float(fold_df["delta_log_likelihood_vs_null"].sum()),
        "mean_test_r2": float(fold_df["test_r2"].mean()),
    }
    return fold_df, summary


def pairwise_model_tests(subject_summary):
    rows = []
    models = list(subject_summary["model_name"].drop_duplicates())
    for i, model_a in enumerate(models):
        for model_b in models[i + 1 :]:
            a = subject_summary[subject_summary["model_name"] == model_a][
                ["subject_id", "cv_log_likelihood"]
            ]
            b = subject_summary[subject_summary["model_name"] == model_b][
                ["subject_id", "cv_log_likelihood"]
            ]
            merged = a.merge(b, on="subject_id", suffixes=("_a", "_b"))
            if len(merged) < 2:
                continue
            delta = merged["cv_log_likelihood_a"] - merged["cv_log_likelihood_b"]
            t_stat, p_value = stats.ttest_rel(
                merged["cv_log_likelihood_a"], merged["cv_log_likelihood_b"]
            )
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_subjects": int(len(merged)),
                    "mean_delta_ll_a_minus_b": float(delta.mean()),
                    "sem_delta_ll": float(stats.sem(delta)),
                    "t": float(t_stat),
                    "p": float(p_value),
                }
            )
    result = pd.DataFrame(rows)
    if len(result):
        from statsmodels.stats.multitest import multipletests
        result['p_holm'] = multipletests(result['p'], method='holm')[1]
    return result


def load_subject_summary_for_epoch(outdir, target_regressor, epoch_label):
    path = outdir / f"subject_model_first_level_cv_likelihood_{target_regressor}_{epoch_label}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing subject-model summary file: {path}")
    return pd.read_csv(path)


def model_score_summary(subject_summary):
    grouped = subject_summary.groupby("model_name")["cv_log_likelihood"]
    summary = grouped.agg(["mean", "sum", "count", "std"]).reset_index()
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["neg_mean"] = -summary["mean"]
    summary["neg_sem"] = summary["sem"]
    summary["neg_sum"] = -summary["sum"]
    summary["mean_neg_cv_log_likelihood"] = summary["neg_mean"]
    summary["sem_neg_cv_log_likelihood"] = summary["neg_sem"]
    summary["aggregate_neg_cv_log_likelihood"] = summary["neg_sum"]
    summary["display_name"] = summary["model_name"].map(display_model_name)
    return summary.sort_values("neg_sum", ascending=False)


def display_model_name(model_name, wrapped=False):
    if wrapped:
        return MODEL_DISPLAY_NAMES_WRAPPED.get(model_name, model_name)
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def key_for_plot_data(model_name):
    return (
        model_name.lower()
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "_")
        .replace(" ", "_")
    )


def model_comparison_colors(model_names, score_by_model):
    fixed_colors = {
        "TD-momentum-alt-goal(G,SG)": "#FFFFFF",
        "TD-momentum-alt-goal\n(G,SG)": "#FFFFFF",
        "Prospective(G,SG)": "#000000",
        "Prospective\n(G,SG)": "#000000",
    }
    other_models = [model for model in model_names if model not in fixed_colors]
    other_scores = [score_by_model[model] for model in other_models]
    if other_scores:
        min_score = min(other_scores)
        max_score = max(other_scores)
    colors = []
    for model in model_names:
        if model in fixed_colors:
            colors.append(fixed_colors[model])
            continue
        if not other_scores or max_score == min_score:
            gray_value = 128
        else:
            normalized_score = (score_by_model[model] - min_score) / (max_score - min_score)
            gray_value = int(224 - normalized_score * 184)
        colors.append(f"#{gray_value:02x}{gray_value:02x}{gray_value:02x}")
    return colors


def consecutive_p_values(subject_summary, ordered_models):
    p_values = []
    for model_a, model_b in zip(ordered_models[:-1], ordered_models[1:]):
        a = subject_summary[subject_summary["model_name"] == model_a][
            ["subject_id", "cv_log_likelihood"]
        ]
        b = subject_summary[subject_summary["model_name"] == model_b][
            ["subject_id", "cv_log_likelihood"]
        ]
        merged = a.merge(b, on="subject_id", suffixes=("_a", "_b"))
        if len(merged) < 2:
            p_values.append(1.0)
            continue
        _, p_value = stats.ttest_rel(
            -merged["cv_log_likelihood_a"],
            -merged["cv_log_likelihood_b"],
        )
        p_values.append(float(p_value) if np.isfinite(p_value) else 1.0)
    return p_values


def plot_model_comparison_bars(
    outdir,
    target_regressor,
    epochs,
    output_prefix=None,
    show=False,
    xlim_right=None,
):
    epoch_tables = {}
    epoch_subjects = {}
    for epoch_label in epochs:
        subject_summary = load_subject_summary_for_epoch(outdir, target_regressor, epoch_label)
        score_summary = model_score_summary(subject_summary)
        epoch_tables[epoch_label] = score_summary
        epoch_subjects[epoch_label] = subject_summary

    max_models = max(len(score_summary) for score_summary in epoch_tables.values())

    fig, axes = plt.subplots(
        1,
        len(epochs),
        figsize=(5.2 * len(epochs), max(4.5, 0.45 * max_models)),
        sharey=False,
    )
    if len(epochs) == 1:
        axes = [axes]

    for idx, (ax, epoch_label) in enumerate(zip(axes, epochs)):
        best_to_worst = (
            epoch_tables[epoch_label]
            .sort_values("neg_sum", ascending=True)["model_name"]
            .tolist()
        )


        model_order = list(reversed(best_to_worst))
        display_order = [
            display_model_name(model_name, wrapped=True)
            for model_name in model_order
        ]
        scores = epoch_tables[epoch_label].set_index("model_name").reindex(model_order)
        print(f"\nAggregate negative CV log likelihood by model ({epoch_label}):")
        print(
            scores[["display_name", "neg_sum"]]
            .sort_values("neg_sum", ascending=True)
            .rename(columns={"display_name": "model", "neg_sum": "aggregate_neg_cv_log_likelihood"})
            .to_string(index=False)
        )
        subject_summary = epoch_subjects[epoch_label].copy()
        subject_summary["neg_cv_log_likelihood"] = -subject_summary["cv_log_likelihood"]
        model_data = {
            display_model_name(model_name, wrapped=True): subject_summary[
                subject_summary["model_name"] == model_name
            ]["neg_cv_log_likelihood"].to_numpy()
            for model_name in model_order
        }
        ordered_data = {
            key_for_plot_data(model_name): model_data[
                display_model_name(model_name, wrapped=True)
            ]
            for model_name in model_order
        }
        fit_values = scores["neg_sum"].tolist()
        zero_error_values = [0.0] * len(fit_values)
        score_by_display = {
            display_model_name(model_name, wrapped=True): float(scores.loc[model_name, "neg_sum"])
            for model_name in model_order
        }
        colors = model_comparison_colors(display_order, score_by_display)
        p_values = consecutive_p_values(subject_summary, model_order)
        draw_significant_bar_plots(
            ax,
            ordered_data,
            display_order,
            fit_values,
            zero_error_values,
            p_values,
            "Neural model-comparison metric",
            epoch_label.capitalize(),
            colors=colors,
        )
        if xlim_right is not None and xlim_right > min(fit_values):
            x_left = min(fit_values) * 0.96
            ax.set_xlim(left=x_left, right=xlim_right)
        elif xlim_right is not None:
            print(
                f"[plot] Requested --xlim-right={xlim_right} is left of the "
                f"{epoch_label} scores; using automatic x-axis limits."
            )
        if idx == 0:
            ax.set_xlabel(
                "Aggregate negative CV log likelihood",
                fontsize=16,
                fontweight="bold",
            )
        else:
            ax.set_xlabel("")

        ax.set_ylabel("Model")
    fig.suptitle(
        "Neural model comparison by epoch",
        y=1.04,
        fontsize=18,
        fontweight="bold",
    )
    fig.tight_layout()

    prefix = output_prefix or f"model_comparison_barplot_BIC_style_{target_regressor}"
    figure_dir = FIGURES_FMRI
    figure_dir.mkdir(parents=True, exist_ok=True)
    png_path = figure_dir / f"{prefix}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    plot_summary = []
    for epoch_label, score_summary in epoch_tables.items():
        epoch_df = score_summary.copy()
        epoch_df.insert(0, "epoch_label", epoch_label)
        plot_summary.append(epoch_df)
    csv_path = outdir / f"{prefix}_summary.csv"
    pd.concat(plot_summary, ignore_index=True).to_csv(csv_path, index=False)

    print(f"Saved to {png_path}")
    print(f"Saved to {csv_path}")
    return png_path, csv_path


def save_model_comparison_table(outdir, target_regressor, epochs, output_prefix=None):
    rows = []
    for epoch_label in epochs:
        subject_summary = load_subject_summary_for_epoch(outdir, target_regressor, epoch_label)
        score_summary = model_score_summary(subject_summary)
        for row in score_summary.itertuples(index=False):
            rows.append(
                {
                    "model_name": row.model_name,
                    "model": display_model_name(row.model_name),
                    "epoch": epoch_label,
                    "aggregate_negative_cv_log_likelihood": row.neg_sum,
                    "mean_negative_cv_log_likelihood": row.neg_mean,
                    "sem_negative_cv_log_likelihood": row.neg_sem,
                    "n_subjects": row.count,
                }
            )

    long_df = pd.DataFrame(rows)
    epoch_order = list(epochs)
    wide = (
        long_df.pivot(index=["model_name", "model"], columns="epoch", values="aggregate_negative_cv_log_likelihood")
        .reset_index()
    )
    available_epochs = [epoch for epoch in epoch_order if epoch in wide.columns]
    wide = wide[["model_name", "model", *available_epochs]]
    if available_epochs:
        wide = wide.sort_values(available_epochs, ascending=True)

    prefix = output_prefix or f"model_comparison_BIC_style_table_{target_regressor}"
    outputs_csv = outdir / f"{prefix}.csv"
    paper_csv = FIGURES_FMRI / f"{prefix}.csv"
    FIGURES_FMRI.mkdir(parents=True, exist_ok=True)
    wide.to_csv(outputs_csv, index=False)
    wide.to_csv(paper_csv, index=False)

    long_csv = outdir / f"{prefix}_long.csv"
    long_df.to_csv(long_csv, index=False)
    print(f"Saved model comparison table to {outputs_csv}")
    print(f"Saved model comparison table to {paper_csv}")
    print(f"Saved long-form table to {long_csv}")
    latex = model_comparison_table_to_latex(wide, available_epochs)
    outputs_tex = outdir / f"{prefix}.tex"
    paper_tex = FIGURES_FMRI / f"{prefix}.tex"
    outputs_tex.write_text(latex)
    paper_tex.write_text(latex)
    print(f"Saved LaTeX table to {outputs_tex}")
    print(f"Saved LaTeX table to {paper_tex}")
    print("\nLaTeX table code:\n")
    print(latex)
    return wide, outputs_csv, paper_csv


def behavior_bic_summary(models, likelihood_type="total"):
    from model_comparisons import ModelComparisons

    comparison = ModelComparisons(
        experiment=0,
        data_type="fmri",
        save_dict=False,
        likelihood_type=likelihood_type,
    )
    rows = []
    for model_name in models:
        try:
            bic_values, _, subjects = comparison.get_model_BIC(model_name, AIC=False)
        except Exception as exc:
            print(f"[skip] behavior BIC {model_name}: {exc}")
            continue
        if len(bic_values) == 0:
            print(f"[skip] behavior BIC {model_name}: no fitted subjects found")
            continue
        rows.append(
            {
                "model_name": model_name,
                "model": display_model_name(model_name),
                "behavior_bic": float(np.nansum(bic_values)),
                "behavior_bic_mean": float(np.nanmean(bic_values)),
                "behavior_bic_sem": float(stats.sem(bic_values, nan_policy="omit"))
                if len(bic_values) > 1
                else np.nan,
                "behavior_n_subjects": int(len(subjects)),
            }
        )
    return pd.DataFrame(rows)


def combined_behavior_neural_table(outdir, target_regressor, epochs, models, output_prefix=None):
    behavior = behavior_bic_summary(models, likelihood_type="total")
    neural_prefix = f"{output_prefix}_neural_only" if output_prefix else None
    neural_wide, _, _ = save_model_comparison_table(
        outdir,
        target_regressor,
        epochs,
        output_prefix=neural_prefix,
    )
    missing_neural = sorted(set(behavior["model_name"]) - set(neural_wide["model_name"]))
    if missing_neural:
        print(
            "[skip] models with behavior BIC but no cached neural CV scores: "
            + ", ".join(missing_neural)
        )
    combined = behavior.merge(neural_wide, on=["model_name", "model"], how="inner")

    available_epochs = [epoch for epoch in epochs if epoch in combined.columns]
    sort_columns = ["behavior_bic", *available_epochs]
    combined = combined.sort_values(sort_columns, ascending=True, na_position="last")

    prefix = (
        f"{output_prefix}_behavior_neural"
        if output_prefix
        else f"model_comparison_behavior_neural_table_{target_regressor}"
    )
    outputs_csv = outdir / f"{prefix}.csv"
    paper_csv = FIGURES_FMRI / f"{prefix}.csv"
    outputs_tex = outdir / f"{prefix}.tex"
    paper_tex = FIGURES_FMRI / f"{prefix}.tex"

    FIGURES_FMRI.mkdir(parents=True, exist_ok=True)
    combined.to_csv(outputs_csv, index=False)
    combined.to_csv(paper_csv, index=False)

    latex = combined_behavior_neural_table_to_latex(combined, available_epochs)
    outputs_tex.write_text(latex)
    paper_tex.write_text(latex)

    print(f"Saved combined behavior/neural table to {outputs_csv}")
    print(f"Saved combined behavior/neural table to {paper_csv}")
    print(f"Saved combined LaTeX table to {outputs_tex}")
    print(f"Saved combined LaTeX table to {paper_tex}")
    print("\nCombined behavior/neural LaTeX table code:\n")
    print(latex)
    return combined, outputs_csv, paper_csv


def latex_escape(text):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = str(text)
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def model_comparison_table_to_latex(wide, epochs):
    epoch_labels = {
        "goal": "Goal",
        "action": "Action",
        "outcome": "Outcome",
    }
    header = "Model & " + " & ".join(epoch_labels.get(epoch, epoch.title()) for epoch in epochs) + r" \\"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-validated vmPFC model comparison. Values are aggregate negative CV log likelihood; lower is better.}",
        r"\label{tab:vmpfc-cv-model-comparison}",
        r"\small",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "r" * len(epochs) + r"@{}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for row in wide.itertuples(index=False):
        model = latex_escape(getattr(row, "model"))
        values = []
        for epoch in epochs:
            value = getattr(row, epoch)
            values.append(f"{value:.1f}" if np.isfinite(value) else "--")
        lines.append(model + " & " + " & ".join(values) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def combined_behavior_neural_table_to_latex(wide, epochs):
    epoch_labels = {
        "goal": "Goal",
        "action": "Action",
        "outcome": "Outcome",
    }
    n_neural_cols = len(epochs)
    neural_header = (
        rf"\multicolumn{{{n_neural_cols}}}{{c}}{{Neural}}"
        if n_neural_cols
        else ""
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Behavioral and neural model comparison. Behavioral values are summed BIC scores from aggregate choice likelihoods; neural values are aggregate negative cross-validated vmPFC log likelihoods. Lower values indicate better model performance for both metrics.}",
        r"\label{tab:behavior-neural-model-comparison}",
        r"\small",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "r" * (1 + n_neural_cols) + r"@{}}",
        r"\toprule",
        r"Model & \multicolumn{1}{c}{Behavior} & " + neural_header + r" \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-" + str(2 + n_neural_cols) + r"}",
        r" & BIC & "
        + " & ".join(epoch_labels.get(epoch, epoch.title()) for epoch in epochs)
        + r" \\",
        r"\midrule",
    ]
    for row in wide.itertuples(index=False):
        model = latex_escape(getattr(row, "model"))
        behavior_value = getattr(row, "behavior_bic")
        values = [f"{behavior_value:.1f}" if np.isfinite(behavior_value) else "--"]
        for epoch in epochs:
            value = getattr(row, epoch)
            values.append(f"{value:.1f}" if np.isfinite(value) else "--")
        lines.append(model + " & " + " & ".join(values) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare first-level model designs by leave-one-run-out vmPFC predictive likelihood."
    )
    parser.add_argument("--subjects", type=int, nargs="*", default=list(ACTIVE_PREPROCESSED))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument(
        "--epochs",
        nargs="+",
        choices=EPOCH_LABELS,
        default=EPOCH_LABELS,
        help="Epoch-specific target regressor to compare.",
    )
    parser.add_argument(
        "--target-regressor",
        default="chosen_goal_value",
        help="Target value regressor, alongside common motion and drift covariates.",
    )
    parser.add_argument("--event-prefix", default=DEFAULT_EVENT_PREFIX)
    parser.add_argument("--space", default="MNI")
    parser.add_argument(
        "--roi",
        choices=["central_vmpfc", "vmpfc"],
        default="vmpfc",
        help="ROI for vmPFC time-series extraction. 'vmpfc' uses the whole VMPFC-mask-final.nii.gz ROI.",
    )
    parser.add_argument("--roi-radius", type=float, default=5.0)
    parser.add_argument(
        "--smoothing",
        type=float,
        default=5,
        help="FWHM value used in first_level.py output names; only used when --require-glm is set.",
    )
    parser.add_argument(
        "--require-glm",
        action="store_true",
        help="Require the saved run-wise *_glm.pkl files in addition to design_matrix.csv files.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--roi-cache-dir",
        type=Path,
        default=None,
        help="Directory for cached extracted vmPFC time series. Defaults to <outdir>/roi_timeseries_cache.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also create a horizontal bar plot from subject-model summary CSVs.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Only create the horizontal bar plot from existing summary CSVs.",
    )
    parser.add_argument(
        "--plot-prefix",
        default=None,
        help="Optional filename prefix for plot outputs.",
    )
    parser.add_argument(
        "--xlim-right",
        type=float,
        default=np.nan,
        help="Right edge of x-axis for horizontal bar plots. Use 'nan' to auto-scale.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the model-comparison figure in addition to saving it.",
    )
    parser.add_argument(
        "--no-show-plot",
        action="store_true",
        help="Do not display the figure when using --plot-only.",
    )
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.outdir is None:
        radius = number_label(args.roi_radius)
        roi_suffix = (
            f"{args.roi}_radius-{radius}mm"
            if args.roi == "central_vmpfc"
            else args.roi
        )
        args.outdir = (
            Path(FMRI_OUTPUTS)
            / "neural_model_comparison"
            / f"first_level_cv_{roi_suffix}"
        )
    args.outdir.mkdir(parents=True, exist_ok=True)
    show_plot = args.show_plot or (args.plot_only and not args.no_show_plot)
    xlim_right = None if np.isnan(args.xlim_right) else args.xlim_right
    if args.plot_only:
        plot_model_comparison_bars(
            args.outdir,
            args.target_regressor,
            args.epochs,
            output_prefix=args.plot_prefix,
            show=show_plot,
            xlim_right=xlim_right,
        )
        combined_behavior_neural_table(
            args.outdir,
            args.target_regressor,
            args.epochs,
            args.models,
            output_prefix=args.plot_prefix,
        )
        return

    allow_missing = False
    roi_cache_dir = args.roi_cache_dir or (args.outdir / "roi_timeseries_cache")
    neural_cache = VmpfcRunCache(args.space, args.roi, args.roi_radius, cache_dir=roi_cache_dir)
    design_cache = DesignMatrixCache(args.smoothing, require_glm=args.require_glm)

    all_pairwise = []
    for epoch_label in args.epochs:
        epoch_start = time.time()
        fold_tables = []
        subject_rows = []
        for subject_id in args.subjects:
            subject_start = time.time()
            for model_name in args.models:
                try:
                    fold_df, summary = cross_validate_subject_model(
                        subject_id=subject_id,
                        model_name=model_name,
                        runs=args.runs,
                        event_prefix=args.event_prefix,
                        epoch_label=epoch_label,
                        target_regressor=args.target_regressor,
                        neural_cache=neural_cache,
                        design_cache=design_cache,
                        allow_missing=allow_missing,
                    )
                except Exception as exc:
                    if allow_missing:
                        print(f"[skip] epoch {epoch_label} subject {subject_id} model {model_name}: {exc}")
                        continue
                    raise
                fold_tables.append(fold_df)
                subject_rows.append(summary)
                print(
                    f"[ok] epoch {epoch_label} subject {subject_id} {model_name}: "
                    f"LL={summary['cv_log_likelihood']:.2f}, "
                    f"dLL(null)={summary['cv_delta_log_likelihood_vs_null']:.2f}"
                )
            print(
                f"[progress] epoch {epoch_label} subject {subject_id} "
                f"finished in {time.time() - subject_start:.1f}s"
            )

        if not subject_rows:
            if allow_missing:
                print(f"[skip] epoch {epoch_label}: no subject/model comparisons completed.")
                continue
            raise RuntimeError(f"No subject/model comparisons completed for epoch {epoch_label}.")

        fold_summary = pd.concat(fold_tables, ignore_index=True)
        subject_summary = pd.DataFrame(subject_rows)
        pairwise_summary = pairwise_model_tests(subject_summary)
        all_pairwise.append(pairwise_summary.assign(epoch=epoch_label))

        target_label = args.target_regressor
        fold_path = args.outdir / f"fold_level_first_level_cv_likelihood_{target_label}_{epoch_label}.csv"
        subject_path = args.outdir / f"subject_model_first_level_cv_likelihood_{target_label}_{epoch_label}.csv"
        pairwise_path = args.outdir / f"pairwise_first_level_cv_likelihood_{target_label}_{epoch_label}.csv"
        fold_summary.to_csv(fold_path, index=False)
        subject_summary.to_csv(subject_path, index=False)
        pairwise_summary.to_csv(pairwise_path, index=False)

        best = (
            subject_summary.groupby("model_name")["cv_log_likelihood"]
            .mean()
            .sort_values(ascending=False)
        )
        print(f"\nMean subject CV log likelihood by model ({epoch_label}):")
        print(best.to_string())
        print(f"\nSaved to {fold_path}")
        print(f"Saved to {subject_path}")
        print(f"Saved to {pairwise_path}")
        print(f"[progress] epoch {epoch_label} finished in {(time.time() - epoch_start) / 60:.1f} min")

    if all_pairwise:
        from statsmodels.stats.multitest import multipletests
        family = pd.concat(all_pairwise, ignore_index=True)
        family['p_holm_all_epochs'] = multipletests(family['p'], method='holm')[1]
        family.to_csv(args.outdir/'pairwise_all_epochs_corrected.csv', index=False)

    if args.plot:
        plot_model_comparison_bars(
            args.outdir,
            args.target_regressor,
            args.epochs,
            output_prefix=args.plot_prefix,
            show=show_plot,
            xlim_right=xlim_right,
        )
        combined_behavior_neural_table(
            args.outdir,
            args.target_regressor,
            args.epochs,
            args.models,
            output_prefix=args.plot_prefix,
        )


if __name__ == "__main__":
    main()
