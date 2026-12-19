#!/usr/bin/env python
# Figure 4A extended timecourse plot: join trial timing/model values to run-level ROI caches,
# align around events, and summarize traces by within-participant momentum tertile.
"""Plot extended central-vmPFC timecourses by chosen-goal momentum tertile.

This uses the run-level vmPFC TR cache produced by
extract_plot_vmpfc_switch_profile.py --profile-type precompute_tr_cache. Each
trial is treated as one extended goal-action-outcome episode, aligned to goal
onset by default, and followed over a longer window rather than split into
separate goal/action/outcome panels.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))

from fmri_datautils import get_run_start_time


BIN_ORDER = ["low", "mid", "high"]
BIN_LABELS = {
    "low": "Low momentum",
    "mid": "Mid momentum",
    "high": "High momentum",
}
BIN_COLORS = {
    "low": "#999999",
    "mid": "#0072B2",
    "high": "#D55E00",
}
PAPER_FIGURES = Path(
    "/Users/hypatia/Caltech/goal-switching-fmri/"
    "papers/hierarchical-goal-selection/GoalSwitching-FMRI/figures"
)
COMPOSITE_CONFOUNDS = [
    "chosen_goal_value",
    "chosen_goal_value_at_goal_onset_time",
    "alt_goal_value_at_goal_onset_time",
    "chosen_goal_value_at_action_onset_time",
    "alt_goal_value_at_action_onset_time",
    "chosen_goal_value_at_outcome_onset_time",
    "alt_goal_value_at_outcome_onset_time",
    "chosen_subgoal_value",
    "chosen_subgoal_value_at_goal_onset_time",
    "alt_subgoal_value_at_goal_onset_time",
    "chosen_goal_perseveration_at_goal_onset_time",
    "subgoal_switch_given_goal_stay_at_goal_onset_time",
    "chosen_subgoal_value_at_action_onset_time",
    "alt_subgoal_value_at_action_onset_time",
    "chosen_goal_perseveration_at_action_onset_time",
    "subgoal_switch_given_goal_stay_at_action_onset_time",
    "chosen_subgoal_value_at_outcome_onset_time",
    "alt_subgoal_value_at_outcome_onset_time",
    "chosen_goal_perseveration_at_outcome_onset_time",
    "subgoal_switch_given_goal_stay_at_outcome_onset_time",
    "chosen_goal_delta_at_outcome_onset_time",
    "chosen_subgoal_delta_at_outcome_onset_time",
]


def sem(values):
    values = pd.Series(values).dropna()
    if len(values) <= 1:
        return np.nan
    return values.std(ddof=1) / np.sqrt(len(values))


# Define low/middle/high momentum within participants rather than pooling their value scales.
def assign_subject_tertiles(trials, value_col):
    frames = []
    for subject_id, sub in trials.groupby("subject_id", sort=False):
        values = pd.to_numeric(sub[value_col], errors="coerce")
        ranks = values.rank(method="average", pct=True)
        labels = pd.Series(index=sub.index, dtype="object")
        labels.loc[ranks <= (1.0 / 3.0)] = "low"
        labels.loc[(ranks > (1.0 / 3.0)) & (ranks < (2.0 / 3.0))] = "mid"
        labels.loc[ranks >= (2.0 / 3.0)] = "high"
        out = sub.copy()
        out["momentum_tertile"] = labels
        frames.append(out)
    return pd.concat(frames, ignore_index=False).dropna(subset=["momentum_tertile"])


def zscore_series(values):
    values = pd.to_numeric(values, errors="coerce").astype(float)
    mean = np.nanmean(values)
    sd = np.nanstd(values, ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return values - mean
    return (values - mean) / sd


def add_standardized_confounds(trials, confounds):
    trials = trials.copy()
    present = [col for col in confounds if col in trials.columns]
    missing = [col for col in confounds if col not in trials.columns]
    standardized = []
    missing_rows = []
    for col in present:
        out_col = f"{col}_z_for_resid"
        trials[out_col] = trials.groupby("subject_id")[col].transform(zscore_series)
        missing_fraction = float(trials[out_col].isna().mean())
        trials[out_col] = trials[out_col].fillna(0.0)
        standardized.append(out_col)
        missing_rows.append(
            {
                "confound": col,
                "standardized_column": out_col,
                "missing_fraction": missing_fraction,
                "status": "used",
            }
        )
    for col in missing:
        missing_rows.append(
            {
                "confound": col,
                "standardized_column": "",
                "missing_fraction": np.nan,
                "status": "missing_from_trials_csv",
            }
        )
    return trials, standardized, pd.DataFrame(missing_rows)


def is_target_value_confound(confound, value_col):
    return confound == value_col or confound.startswith(f"{value_col}_at_")


def display_roi_label(args):
    if args.roi_label:
        return args.roi_label
    if args.roi == "central_vmpfc":
        return "vmPFC"
    return args.roi


def cache_path(cache_dir, subject_id, run, space, roi, roi_radius):
    radius = f"{roi_radius:g}"
    return (
        Path(cache_dir)
        / f"sub-{int(subject_id):03d}_run-{int(run)}_{space}_{roi}_radius-{radius}.npz"
    )


def add_next_trial_onset(trials, onset_col):
    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", onset_col]
        if col in trials.columns
    ]
    trials = trials.sort_values(sort_cols).copy()
    group_cols = [col for col in ["subject_id", "run_num"] if col in trials.columns]
    trials["next_trial_onset_time"] = trials.groupby(group_cols)[onset_col].shift(-1)
    return trials


def add_goal_streak_boundaries(trials, onset_col):
    required = {"subject_id", "run_num", "goal_selected", onset_col}
    missing = sorted(required - set(trials.columns))
    if missing:
        raise ValueError(f"Goal-switch truncation needs columns: {missing}")

    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", onset_col]
        if col in trials.columns
    ]
    trials = trials.sort_values(sort_cols).copy()
    trials["goal_streak_start_onset_time"] = np.nan
    trials["next_goal_switch_onset_time"] = np.nan

    for _, idx in trials.groupby(["subject_id", "run_num"], sort=False).groups.items():
        run = trials.loc[idx].copy()
        goals = run["goal_selected"].to_numpy()
        onsets = pd.to_numeric(run[onset_col], errors="coerce").to_numpy(dtype=float)
        streak_id = pd.Series(goals).ne(pd.Series(goals).shift()).cumsum().to_numpy()
        streak_starts = {}
        next_switches = {}
        unique_streaks = pd.unique(streak_id)
        for pos, sid in enumerate(unique_streaks):
            members = np.flatnonzero(streak_id == sid)
            start_pos = members[0]
            next_start = (
                np.flatnonzero(streak_id == unique_streaks[pos + 1])[0]
                if pos + 1 < len(unique_streaks)
                else None
            )
            streak_starts[sid] = onsets[start_pos]
            next_switches[sid] = onsets[next_start] if next_start is not None else np.inf
        trials.loc[run.index, "goal_streak_start_onset_time"] = [
            streak_starts[sid] for sid in streak_id
        ]
        trials.loc[run.index, "next_goal_switch_onset_time"] = [
            next_switches[sid] for sid in streak_id
        ]
    return trials


# Sample cached run signals on the event-relative time axis while retaining trial identifiers.
def align_timecourses(trials, args):
    rel_times = np.round(
        np.arange(args.window_start, args.window_end + 1e-9, args.tr),
        6,
    )
    run_cache = {}
    rows = []
    skips = {
        "missing_cache": 0,
        "bad_onset": 0,
        "out_of_bounds": 0,
    }

    for row in trials.itertuples(index=False):
        subject_id = int(row.subject_id)
        run = int(row.run_num)
        path = cache_path(
            args.tr_cache_dir,
            subject_id,
            run,
            args.space,
            args.roi,
            args.roi_radius,
        )
        if path not in run_cache:
            if not path.exists():
                run_cache[path] = None
            else:
                cache = np.load(path)
                run_cache[path] = cache["y"].astype(float)
        y = run_cache[path]
        if y is None:
            skips["missing_cache"] += 1
            continue

        onset_abs = pd.to_numeric(getattr(row, args.align_onset_col), errors="coerce")
        if not np.isfinite(onset_abs):
            skips["bad_onset"] += 1
            continue

        run_start = get_run_start_time(subject_id, run)
        onset_run = float(onset_abs) - float(run_start)
        run_times = np.arange(len(y)) * args.tr
        sample_times = onset_run + rel_times
        run_valid = (sample_times >= run_times[0]) & (sample_times <= run_times[-1])
        if run_valid.mean() < args.min_valid_fraction:
            skips["out_of_bounds"] += 1
            continue
        valid = run_valid.copy()
        if args.truncate_at_goal_switch:
            streak_start = pd.to_numeric(
                getattr(row, "goal_streak_start_onset_time", np.nan),
                errors="coerce",
            )
            next_switch = pd.to_numeric(
                getattr(row, "next_goal_switch_onset_time", np.inf),
                errors="coerce",
            )
            lower = float(streak_start) - float(run_start) if np.isfinite(streak_start) else -np.inf
            upper = float(next_switch) - float(run_start) if np.isfinite(next_switch) else np.inf
            valid &= (sample_times >= lower) & (sample_times < upper)

        values = np.interp(sample_times, run_times, y, left=np.nan, right=np.nan)
        for rel_t, value, is_valid in zip(rel_times, values, valid):
            if not is_valid or not np.isfinite(value):
                continue
            rows.append(
                {
                    "subject_id": subject_id,
                    "run_num": run,
                    "block_num": getattr(row, "block_num", np.nan),
                    "trial_num": getattr(row, "trial_num", np.nan),
                    "momentum_tertile": row.momentum_tertile,
                    "momentum_value": getattr(row, args.value_col),
                    "time_s": float(rel_t),
                    "vmpfc_z": float(value),
                    **{
                        confound_col: getattr(row, confound_col)
                        for confound_col in args.standardized_confound_cols
                    },
                }
            )

    aligned = pd.DataFrame(rows)
    if aligned.empty:
        raise RuntimeError(f"No aligned rows were created. Skips: {skips}")
    return aligned, skips


def residualize_timecourse(aligned, confound_cols):
    aligned = aligned.copy()
    aligned["vmpfc_resid"] = np.nan
    diagnostics = []
    for time_s, idx in aligned.groupby("time_s").groups.items():
        df = aligned.loc[idx].copy()
        subject_dummies = pd.get_dummies(
            df["subject_id"].astype(str),
            prefix="subject",
            drop_first=True,
            dtype=float,
        )
        design_parts = [
            pd.Series(1.0, index=df.index, name="intercept"),
        ]
        if confound_cols:
            design_parts.append(df[confound_cols].astype(float))
        design_parts.append(subject_dummies)
        design = pd.concat(design_parts, axis=1)
        y = df["vmpfc_z"].astype(float).to_numpy()
        x = design.to_numpy(dtype=float)
        coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        aligned.loc[idx, "vmpfc_resid"] = y - x @ coef
        diagnostics.append(
            {
                "time_s": time_s,
                "n_rows": len(df),
                "n_subjects": df["subject_id"].nunique(),
                "rank": rank,
                "n_regressors": x.shape[1],
            }
        )
    return aligned, pd.DataFrame(diagnostics)


# Aggregate aligned observations to the summaries and uncertainty used by plotting.
def summarize(aligned, value_col="vmpfc_z"):
    subject_time = (
        aligned.groupby(["subject_id", "momentum_tertile", "time_s"], as_index=False)
        .agg(
            vmpfc_signal=(value_col, "mean"),
            n_trials=(value_col, "size"),
        )
    )
    summary = (
        subject_time.groupby(["momentum_tertile", "time_s"], as_index=False)
        .agg(
            mean_vmpfc=("vmpfc_signal", "mean"),
            sem_vmpfc=("vmpfc_signal", sem),
            n_subjects=("subject_id", "nunique"),
            n_trials=("n_trials", "sum"),
        )
        .sort_values(["momentum_tertile", "time_s"])
    )
    counts = (
        aligned.groupby("momentum_tertile", as_index=False)
        .agg(
            n_subjects=("subject_id", "nunique"),
            n_trials=(
                "vmpfc_z",
                lambda x: aligned.loc[
                    x.index, ["subject_id", "run_num", "trial_num"]
                ]
                .drop_duplicates()
                .shape[0],
            ),
        )
    )
    return subject_time, summary, counts


def event_markers(trials, args):
    marker_specs = [
        ("Action onset", "action_onset_time"),
        ("Outcome onset", "outcome_onset_time"),
        ("Next trial onset", "next_trial_onset_time"),
    ]
    rows = []
    align = pd.to_numeric(trials[args.align_onset_col], errors="coerce")
    for label, col in marker_specs:
        if col not in trials.columns:
            continue
        rel = pd.to_numeric(trials[col], errors="coerce") - align
        rel = rel.replace([np.inf, -np.inf], np.nan).dropna()
        rel = rel[(rel >= args.window_start) & (rel <= args.window_end)]
        if rel.empty:
            continue
        rows.append(
            {
                "event": label,
                "median_time_s": float(rel.median()),
                "mean_time_s": float(rel.mean()),
                "n_trials": int(len(rel)),
            }
        )
    return pd.DataFrame(rows)


def all_trial_event_density(trials, args):
    if not args.mark_all_trial_events:
        return pd.DataFrame()
    event_cols = [
        ("goal", "goal_onset_time"),
        ("action", "action_onset_time"),
        ("outcome", "outcome_onset_time"),
    ]
    present = [(name, col) for name, col in event_cols if col in trials.columns]
    if not present:
        return pd.DataFrame()

    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", args.align_onset_col]
        if col in trials.columns
    ]
    trials = trials.sort_values(sort_cols).copy()
    rows = []
    for (subject_id, run_num), run_df in trials.groupby(["subject_id", "run_num"]):
        run_df = run_df.reset_index(drop=True)
        anchor_onsets = pd.to_numeric(run_df[args.align_onset_col], errors="coerce")
        for anchor_idx, anchor_onset in anchor_onsets.items():
            if not np.isfinite(anchor_onset):
                continue
            anchor_trial = run_df.loc[anchor_idx]
            for event_name, event_col in present:
                rel = pd.to_numeric(run_df[event_col], errors="coerce") - anchor_onset
                rel = rel.replace([np.inf, -np.inf], np.nan).dropna()
                rel = rel[(rel >= args.window_start) & (rel <= args.window_end)]
                if rel.empty:
                    continue
                rows.extend(
                    {
                        "anchor_subject_id": subject_id,
                        "anchor_run_num": run_num,
                        "anchor_trial_num": anchor_trial.get("trial_num", np.nan),
                        "event": event_name,
                        "relative_time_s": float(value),
                    }
                    for value in rel
                )
    event_rows = pd.DataFrame(rows)
    if event_rows.empty:
        return event_rows

    bin_width = args.event_marker_bin_width
    edges = np.arange(args.window_start, args.window_end + bin_width, bin_width)
    density_rows = []
    for event_name, event_df in event_rows.groupby("event"):
        counts, edges = np.histogram(event_df["relative_time_s"], bins=edges)
        centers = edges[:-1] + np.diff(edges) / 2
        max_count = counts.max() if len(counts) else 0
        for center, count in zip(centers, counts):
            density_rows.append(
                {
                    "event": event_name,
                    "time_s": float(center),
                    "count": int(count),
                    "density": float(count / max_count) if max_count > 0 else 0.0,
                }
            )
    return pd.DataFrame(density_rows), event_rows


def neighbor_trial_onset_markers(trials, args):
    if not args.mark_neighbor_trial_onsets:
        return pd.DataFrame()
    onset_col = args.align_onset_col
    if onset_col not in trials.columns:
        return pd.DataFrame()

    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", onset_col]
        if col in trials.columns
    ]
    trials = trials.sort_values(sort_cols).copy()
    rows = []
    for (subject_id, run_num), run_df in trials.groupby(["subject_id", "run_num"]):
        run_df = run_df.reset_index(drop=True)
        onsets = pd.to_numeric(run_df[onset_col], errors="coerce")
        for anchor_idx, anchor_onset in onsets.items():
            if not np.isfinite(anchor_onset):
                continue
            rel = onsets - anchor_onset
            for other_idx, rel_time in rel.items():
                if not np.isfinite(rel_time):
                    continue
                if rel_time < args.window_start or rel_time > args.window_end:
                    continue
                rows.append(
                    {
                        "anchor_subject_id": subject_id,
                        "anchor_run_num": run_num,
                        "anchor_trial_index": int(anchor_idx),
                        "trial_offset": int(other_idx - anchor_idx),
                        "relative_time_s": float(rel_time),
                    }
                )
    marker_rows = pd.DataFrame(rows)
    if marker_rows.empty:
        return marker_rows
    return (
        marker_rows.groupby("trial_offset", as_index=False)
        .agg(
            median_time_s=("relative_time_s", "median"),
            mean_time_s=("relative_time_s", "mean"),
            n_anchors=("relative_time_s", "size"),
        )
        .sort_values("trial_offset")
    )


def plot(
    summary,
    markers,
    counts,
    args,
    event_density=None,
    event_rows=None,
    trial_onset_markers=None,
):
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    for bin_label in BIN_ORDER:
        df = summary[summary["momentum_tertile"] == bin_label].sort_values("time_s")
        if df.empty:
            continue
        x = df["time_s"].to_numpy(dtype=float)
        y = df["mean_vmpfc"].to_numpy(dtype=float)
        err = df["sem_vmpfc"].to_numpy(dtype=float)
        ax.plot(
            x,
            y,
            color=BIN_COLORS[bin_label],
            lw=2.7,
            label=BIN_LABELS[bin_label],
        )
        ax.fill_between(
            x,
            y - err,
            y + err,
            color=BIN_COLORS[bin_label],
            alpha=0.16,
            linewidth=0,
        )

    ax.axvline(0, color="0.15", lw=1.0, alpha=0.7)
    if not markers.empty and not args.mark_neighbor_trial_onsets:
        marker_colors = {
            "Action onset": "0.45",
            "Outcome onset": "0.35",
            "Next trial onset": "0.2",
        }
        for _, row in markers.iterrows():
            ax.axvline(
                row["median_time_s"],
                color=marker_colors.get(row["event"], "0.45"),
                lw=0.9,
                alpha=0.45,
                linestyle="--",
            )
            ax.text(
                row["median_time_s"],
                0.98,
                row["event"],
                transform=ax.get_xaxis_transform(),
                rotation=90,
                ha="right",
                va="top",
                fontsize=8,
                color="0.25",
            )

    if trial_onset_markers is not None and not trial_onset_markers.empty:
        marker_df = trial_onset_markers[
            (trial_onset_markers["median_time_s"] >= args.window_start)
            & (trial_onset_markers["median_time_s"] <= args.window_end)
        ].copy()
        for _, row in marker_df.iterrows():
            alpha = 0.65 if row["trial_offset"] == 0 else 0.32
            lw = 1.0 if row["trial_offset"] == 0 else 0.75
            ax.axvline(
                row["median_time_s"],
                color="0.55",
                lw=lw,
                alpha=alpha,
                linestyle="--",
                zorder=0,
            )
            if row["trial_offset"] in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
                label = "T0" if row["trial_offset"] == 0 else f"T{int(row['trial_offset']):+d}"
                ax.text(
                    row["median_time_s"],
                    0.98,
                    label,
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="right",
                    va="top",
                    fontsize=7,
                    color="0.35",
                )
    elif event_rows is not None and not event_rows.empty:
        all_times = np.sort(event_rows["relative_time_s"].dropna().round(2).unique())
        for time_s in all_times:
            ax.axvline(
                time_s,
                color="0.74",
                lw=0.45,
                alpha=0.18,
                linestyle="--",
                zorder=0,
            )
    elif event_density is not None and not event_density.empty:
        for time_s in sorted(event_density.loc[event_density["count"] > 0, "time_s"].unique()):
            ax.axvline(
                time_s,
                color="0.78",
                lw=0.5,
                alpha=0.18,
                linestyle="--",
                zorder=0,
            )

    ax.axhline(0, color="0.25", lw=0.85, alpha=0.55)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(args.window_start, args.window_end)
    ax.set_xlabel(f"Time from {args.align_label} (s)", fontsize=16)
    roi_label = display_roi_label(args)
    ylabel = f"{roi_label} signal (run z)"
    if args.residualize_confounds:
        ylabel = f"{roi_label} residual signal (run z)"
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(axis="both", labelsize=13)
    ax.legend(frameon=False, loc="best", fontsize=14)

    fig.tight_layout()
    return fig


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Plot an extended vmPFC timecourse aligned to trial onset and split "
            "by low/mid/high chosen-goal momentum."
        )
    )
    parser.add_argument(
        "--trials-csv",
        type=Path,
        default=Path(
            "figures/vmpfc_switch_profile/"
            "central_vmpfc_outcome_interval_activation_profile_merged_trials_momentum.csv"
        ),
    )
    parser.add_argument(
        "--tr-cache-dir",
        "--roi-time-series-cache-dir",
        dest="tr_cache_dir",
        type=Path,
        default=Path(
            "/Users/hypatia/Caltech/data/outputs/cache/"
            "vmpfc_switch_profile/tr_timeseries/central_vmpfc"
        ),
    )
    parser.add_argument("--outdir", type=Path, default=PAPER_FIGURES)
    parser.add_argument(
        "--output-stem",
        default=(
            "cached_vmpfc_extended_trial_timecourse_by_chosen_goal_momentum_tertile_"
            "pre40_post40_goal_streak_truncated_resid_confounds_trial_onset_markers"
        ),
    )
    parser.add_argument("--value-col", default="chosen_goal_value")
    parser.add_argument(
        "--title",
        default="Extended vmPFC timecourse by momentum of chosen goal",
    )
    parser.add_argument("--align-onset-col", default="goal_onset_time")
    parser.add_argument("--align-label", default="trial/goal onset")
    parser.add_argument("--window-start", type=float, default=-40)
    parser.add_argument("--window-end", type=float, default=40)
    parser.add_argument("--tr", type=float, default=1.12)
    parser.add_argument("--min-valid-fraction", type=float, default=0.8)
    parser.add_argument("--roi", default="central_vmpfc")
    parser.add_argument("--roi-label", default=None)
    parser.add_argument("--roi-radius", type=float, default=5.0)
    parser.add_argument("--space", default="MNI")
    parser.add_argument(
        "--mark-all-trial-events",
        action="store_true",
        help=(
            "Add event-onset density rugs for all goal/action/outcome onsets "
            "falling within the plotted window around each aligned trial."
        ),
    )
    parser.add_argument(
        "--mark-neighbor-trial-onsets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Mark median goal/trial onset times for neighboring trials around "
            "the aligned trial. These are vertical dashed trial-onset lines."
        ),
    )
    parser.add_argument(
        "--event-marker-bin-width",
        type=float,
        default=1.12,
        help="Bin width in seconds for aggregated all-trial event-onset markers.",
    )
    parser.add_argument(
        "--residualize-confounds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Residualize vmPFC timecourse at each relative time point against "
            "non-target composite_goal_subgoal event factors and subject effects."
        ),
    )
    parser.add_argument(
        "--truncate-at-goal-switch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Clip each neural timecourse to the contiguous goal streak containing "
            "the T=0 trial. Samples before the streak starts or after the next "
            "goal switch are omitted."
        ),
    )
    parser.add_argument(
        "--confounds",
        nargs="*",
        default=COMPOSITE_CONFOUNDS,
        help=(
            "Trialwise confound columns to residualize from vmPFC when "
            "--residualize-confounds is set. Defaults to non-chosen-goal-value "
            "factors from composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    trials = pd.read_csv(args.trials_csv)
    required = ["subject_id", "run_num", args.value_col, args.align_onset_col]
    missing = [col for col in required if col not in trials.columns]
    if missing:
        raise ValueError(f"Missing required columns in {args.trials_csv}: {missing}")

    trials = trials.dropna(subset=["subject_id", "run_num", args.value_col]).copy()
    trials = add_next_trial_onset(trials, args.align_onset_col)
    if args.truncate_at_goal_switch:
        trials = add_goal_streak_boundaries(trials, args.align_onset_col)
    trials = assign_subject_tertiles(trials, args.value_col)
    confound_info = pd.DataFrame()
    args.standardized_confound_cols = []
    if args.residualize_confounds:
        args.confounds = [
            col for col in args.confounds if not is_target_value_confound(col, args.value_col)
        ]
        trials, args.standardized_confound_cols, confound_info = add_standardized_confounds(
            trials,
            args.confounds,
        )
    markers = event_markers(trials, args)
    event_density = pd.DataFrame()
    event_rows = pd.DataFrame()
    if args.mark_all_trial_events:
        event_density, event_rows = all_trial_event_density(trials, args)
    trial_onset_markers = neighbor_trial_onset_markers(trials, args)
    aligned, skips = align_timecourses(trials, args)
    residual_diagnostics = pd.DataFrame()
    signal_col = "vmpfc_z"
    if args.residualize_confounds:
        aligned, residual_diagnostics = residualize_timecourse(
            aligned,
            args.standardized_confound_cols,
        )
        signal_col = "vmpfc_resid"
    subject_time, summary, counts = summarize(aligned, value_col=signal_col)

    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.outdir / args.output_stem
    aligned.to_csv(stem.with_name(stem.name + "_aligned_rows.csv"), index=False)
    subject_time.to_csv(stem.with_name(stem.name + "_subject_timecourse.csv"), index=False)
    summary.to_csv(stem.with_name(stem.name + "_summary.csv"), index=False)
    counts.to_csv(stem.with_name(stem.name + "_counts.csv"), index=False)
    markers.to_csv(stem.with_name(stem.name + "_event_markers.csv"), index=False)
    if args.mark_all_trial_events:
        event_density.to_csv(
            stem.with_name(stem.name + "_all_trial_event_density.csv"),
            index=False,
        )
        event_rows.to_csv(
            stem.with_name(stem.name + "_all_trial_event_rows.csv"),
            index=False,
        )
    if args.mark_neighbor_trial_onsets:
        trial_onset_markers.to_csv(
            stem.with_name(stem.name + "_neighbor_trial_onset_markers.csv"),
            index=False,
        )
    pd.DataFrame([skips]).to_csv(stem.with_name(stem.name + "_skips.csv"), index=False)
    if args.residualize_confounds:
        confound_info.to_csv(stem.with_name(stem.name + "_confounds.csv"), index=False)
        residual_diagnostics.to_csv(
            stem.with_name(stem.name + "_residualization_diagnostics.csv"),
            index=False,
        )

    fig = plot(
        summary,
        markers,
        counts,
        args,
        event_density=event_density,
        event_rows=event_rows,
        trial_onset_markers=trial_onset_markers,
    )
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Wrote {stem.with_suffix('.png')}")

    print(f"Skips: {skips}")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
