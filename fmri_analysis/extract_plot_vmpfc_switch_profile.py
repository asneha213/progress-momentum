#!/usr/bin/env python
# Figure 4A cache/plot entry point. Profile type selects trial-beta extraction, run-level TR
# caching, or design-derived value components; these products are not interchangeable.
"""
Extract trialwise central-vmPFC beta-series values and plot switch-aligned profiles.

This script is meant for the cluster side of the workflow, where the beta-series
NIfTIs are available under FMRI_OUTPUTS. It has two separable steps:

1. extract: average each trialwise beta map inside a central-vmPFC ROI and save
   a reusable CSV cache.
2. plot: merge the cached betas with model/behavior rows, align trials around
   goal switches, and plot vmPFC beta before versus after the switch.

Example cluster usage:

    python fmri_analysis/extract_plot_vmpfc_switch_profile.py \\
        --extract --plot \\
        --epoch outcome \\
        --subjects 10 11 12 13 14 15 16 17 18 19 20 21 24 25 26 28 29 30 31 32 33 34 35 36 37 38 39 41 42

If the cache already exists, omit --extract and run with --plot only.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn import image
from nilearn.maskers import NiftiMasker

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))

from beta_series import BetaSeriesModeling
from fir_utils import get_roi_mask
from fmri_datautils import ACTIVE_PREPROCESSED, FMRI_OUTPUTS, get_run_start_time

try:
    from fmri_datautils import CACHE_DIR
except ImportError:
    CACHE_DIR = str(Path(FMRI_OUTPUTS) / "cache")

from compare_first_level_vmpfc_cv_likelihood import (
    DesignMatrixCache,
    VmpfcRunCache,
    build_run_data,
    event_name_for_model,
    is_nuisance_column,
    residualize_against_controls,
    target_column_name,
    zscore_within_run,
)


EPOCH_TO_LABEL = {
    "goal": "G",
    "action": "A",
    "outcome": "O",
    "prev_outcome": "PO",
}

GOAL_PROGRESS_POST = {
    "SH": "SH_progress_post",
    "BR": "BR_progress_post",
    "HO": "HO_progress_post",
}

GOAL_VALUE_COLS = {
    "SH": "SH_value",
    "BR": "BR_value",
    "HO": "HO_value",
}

COMPOSITE_OUTCOME_CHOSEN_GOAL_VALUE_CONFOUNDS = [
    "chosen_subgoal_value",
    "alt_subgoal_value",
    "alt_goal_value",
    "chosen_goal_perseveration",
    "subgoal_switch_given_goal_stay",
    "chosen_goal_delta",
    "chosen_subgoal_delta",
]

DEFAULT_CONFOUNDS = COMPOSITE_OUTCOME_CHOSEN_GOAL_VALUE_CONFOUNDS


def sem(values):
    values = pd.Series(values).dropna()
    if len(values) <= 1:
        return np.nan
    return values.std(ddof=1) / np.sqrt(len(values))


def zscore(values):
    values = np.asarray(values, dtype=float)
    mean = np.nanmean(values)
    sd = np.nanstd(values, ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return values - mean
    return (values - mean) / sd


def residualize(y, confounds):
    y = np.asarray(y, dtype=float)
    x = np.asarray(confounds, dtype=float)
    good = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    out = np.full(y.shape, np.nan, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        return y
    if good.sum() <= x.shape[1] + 1:
        return out
    design = np.column_stack([np.ones(good.sum()), x[good]])
    beta_hat = np.linalg.lstsq(design, y[good], rcond=None)[0]
    out[good] = y[good] - design @ beta_hat
    return out


def standardize_confounds_within_subject(df, confounds):
    df = df.copy()
    standardized_cols = []
    for confound in confounds:
        out_col = f"{confound}__resid_confound_z"
        df[out_col] = np.nan
        for subject_id, idx in df.groupby("subject_id").groups.items():
            values = pd.to_numeric(df.loc[idx, confound], errors="coerce").to_numpy(dtype=float)
            good = np.isfinite(values)
            if good.sum() <= 1:
                z = np.zeros_like(values, dtype=float)
            else:
                mean = np.nanmean(values)
                sd = np.nanstd(values, ddof=0)
                if not np.isfinite(sd) or sd == 0:
                    sd = 1.0
                z = (values - mean) / sd
                z[~good] = 0.0
            df.loc[idx, out_col] = z
        standardized_cols.append(out_col)
    return df, standardized_cols


def default_cache_dir():
    return Path(CACHE_DIR) / "vmpfc_switch_profile"


def cache_filename(args):
    return (
        f"trialwise_{args.roi}_radius-{args.roi_radius:g}mm_"
        f"{args.epoch}_{args.series_type}_{args.space}.csv"
    )


def extract_epoch_roi_betas(subject_id, run, args):
    epoch_label = EPOCH_TO_LABEL[args.epoch]
    beta_maps, labels = BetaSeriesModeling(space=args.space).load_beta_series_maps(
        subject_id, run, args.beta_event, series_type=args.series_type
    )
    trial_labels = list(labels["trial_type"])
    keep = [
        idx
        for idx, label in enumerate(trial_labels)
        if str(label).startswith(f"{epoch_label}__")
    ]
    if not keep:
        raise ValueError(
            f"No labels beginning with {epoch_label}__ for subject {subject_id}, run {run}"
        )

    selected_maps = image.index_img(beta_maps, keep)
    roi_mask = get_roi_mask(
        args.roi,
        reference_img=selected_maps,
        central_vmpfc_radius=args.roi_radius,
    )
    masker = NiftiMasker(mask_img=roi_mask, standardize=False)
    voxel_values = masker.fit_transform(selected_maps)
    if voxel_values.shape[1] == 0:
        raise ValueError(
            f"{args.roi} has zero voxels after resampling for subject {subject_id}, run {run}"
        )

    return pd.DataFrame(
        {
            "subject_id": subject_id,
            "run_num": run,
            "trial_index_within_run": np.arange(len(keep)),
            "beta_label": [trial_labels[idx] for idx in keep],
            "roi": args.roi,
            "epoch": args.epoch,
            "vmpfc_beta": np.mean(voxel_values, axis=1),
            "n_voxels": voxel_values.shape[1],
        }
    )


# Separate image extraction from plotting so later figure changes can reuse the CSV cache.
def extract_cache(args):
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.cache_dir / cache_filename(args)
    if out_csv.exists() and not args.force:
        print(f"[cache exists] {out_csv}")
        return out_csv

    tables = []
    for subject_id in args.subjects:
        for run in args.runs:
            try:
                table = extract_epoch_roi_betas(subject_id, run, args)
            except Exception as exc:
                if args.strict:
                    raise
                print(f"[skip] subject {subject_id} run {run}: {exc}")
                continue
            tables.append(table)
            print(
                f"[ok] subject {subject_id} run {run}: "
                f"{len(table)} {args.epoch} betas, {int(table['n_voxels'].median())} voxels"
            )

    if not tables:
        raise RuntimeError("No vmPFC beta rows were extracted.")

    betas = pd.concat(tables, ignore_index=True)
    betas.to_csv(out_csv, index=False)
    print(f"Wrote trialwise beta cache: {out_csv}")
    return out_csv


def load_model_table(args):
    model = pd.read_csv(args.model_csv)
    required = {"subject_id", "run_num", "block_num", "trial_num", "goal_selected"}
    missing = required - set(model.columns)
    if missing:
        raise ValueError(f"Model CSV is missing required columns: {sorted(missing)}")
    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", "outcome_onset_time"]
        if col in model.columns
    ]
    model = model.sort_values(sort_cols).copy()
    model["trial_index_within_run"] = model.groupby(["subject_id", "run_num"]).cumcount()
    model = add_composite_event_derived_confounds(model)
    return model


def add_composite_event_derived_confounds(df):
    df = df.copy()
    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", "outcome_onset_time"]
        if col in df.columns
    ]
    df = df.sort_values(sort_cols)

    if "subgoal_switch_given_goal_stay" not in df.columns:
        required = {"subject_id", "run_num", "goal_selected", "subgoal_selected"}
        if required.issubset(df.columns):
            grouped = df.groupby(["subject_id", "run_num"], sort=False)
            goal_same = df["goal_selected"].eq(grouped["goal_selected"].shift())
            subgoal_same = df["subgoal_selected"].eq(grouped["subgoal_selected"].shift())
            df["subgoal_switch_given_goal_stay"] = (
                goal_same & ~subgoal_same
            ).astype(float)
            first_in_run = grouped.cumcount() == 0
            df.loc[first_in_run, "subgoal_switch_given_goal_stay"] = 0.0

    return df


# Join extracted beta values to the behavioral/model table before constructing aligned profiles.
def merge_beta_model(beta_csv, args):
    betas = pd.read_csv(beta_csv)
    model = load_model_table(args)
    merged = model.merge(
        betas,
        on=["subject_id", "run_num", "trial_index_within_run"],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["vmpfc_beta", "goal_selected"]).reset_index(drop=True)
    if merged.empty:
        raise RuntimeError("No rows remained after merging vmPFC beta cache with model CSV.")
    return merged


def add_processed_beta(df, args):
    df = df.copy()
    beta_col = "vmpfc_beta"
    if not args.confounds:
        raise ValueError("Confounds are required for vmPFC beta profiles.")

    missing = [col for col in args.confounds if col not in df.columns]
    if missing:
        raise ValueError(f"Required confounds not found in merged table: {missing}")
    if any(col in {"goal_switch", "goal_stay"} for col in args.confounds):
        print(
            "[warning] goal_switch/goal_stay are in the residualization set. "
            "Those variables define the switch alignment and can remove or invert "
            "the switch-locked profile."
        )

    df["vmpfc_beta_resid"] = np.nan
    df, residual_confound_cols = standardize_confounds_within_subject(df, args.confounds)
    for subject_id, idx in df.groupby("subject_id").groups.items():
        sub = df.loc[idx]
        df.loc[idx, "vmpfc_beta_resid"] = residualize(
            sub["vmpfc_beta"].to_numpy(dtype=float),
            sub[residual_confound_cols].to_numpy(dtype=float),
        )
    beta_col = "vmpfc_beta_resid"

    if args.zscore_subject:
        z_col = f"{beta_col}_z"
        df[z_col] = df.groupby("subject_id")[beta_col].transform(zscore)
        beta_col = z_col

    return df, beta_col


# Express trial-beta observations relative to goal switches for across-event summaries.
def switch_aligned_beta_rows(df, beta_col, args):
    rows = []
    counts = {"candidate_switches": 0, "completion_excluded": 0, "kept_switches": 0}
    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", "outcome_onset_time"]
        if col in df.columns
    ]
    df = df.sort_values(sort_cols)

    for (subject_id, block_num), block_df in df.groupby(["subject_id", "block_num"]):
        block_df = block_df.dropna(subset=["goal_selected"]).reset_index(drop=True)
        for switch_idx in range(1, len(block_df)):
            old_goal = block_df.loc[switch_idx - 1, "goal_selected"]
            new_goal = block_df.loc[switch_idx, "goal_selected"]
            if old_goal == new_goal:
                continue

            counts["candidate_switches"] += 1
            if args.exclude_completion_switches:
                progress_col = GOAL_PROGRESS_POST.get(old_goal)
                if progress_col in block_df.columns:
                    completed = (
                        pd.to_numeric(block_df.loc[switch_idx - 1, progress_col], errors="coerce")
                        >= args.completion_progress
                    )
                    if bool(completed):
                        counts["completion_excluded"] += 1
                        continue

            counts["kept_switches"] += 1
            event_id = f"{subject_id}_{block_num}_{switch_idx}"

            for lag in range(1, args.max_pre + 1):
                row_idx = switch_idx - lag
                if row_idx < 0 or block_df.loc[row_idx, "goal_selected"] != old_goal:
                    break
                beta_value = block_df.loc[row_idx, beta_col]
                if np.isfinite(beta_value):
                    rows.append(
                        {
                            "subject_id": subject_id,
                            "block_num": block_num,
                            "switch_event": event_id,
                            "phase": "before_switch",
                            "trial_index": -lag,
                            "goal": old_goal,
                            "beta": beta_value,
                        }
                    )

            for lag in range(1, args.max_post + 1):
                row_idx = switch_idx + lag - 1
                if row_idx >= len(block_df) or block_df.loc[row_idx, "goal_selected"] != new_goal:
                    break
                beta_value = block_df.loc[row_idx, beta_col]
                if np.isfinite(beta_value):
                    rows.append(
                        {
                            "subject_id": subject_id,
                            "block_num": block_num,
                            "switch_event": event_id,
                            "phase": "after_switch",
                            "trial_index": lag,
                            "goal": new_goal,
                            "beta": beta_value,
                        }
                    )

    aligned = pd.DataFrame(rows)
    if aligned.empty:
        raise RuntimeError("No switch-aligned beta rows were created.")
    return aligned, counts


def switch_aligned_encoding_rows(df, args):
    rows = []
    counts = {"candidate_switches": 0, "completion_excluded": 0, "kept_switches": 0}
    required = ["vmpfc_beta", *args.confounds]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Encoding profile is missing required columns: {missing}")
    missing_goal_value_cols = [
        col for col in GOAL_VALUE_COLS.values() if col not in df.columns
    ]
    if missing_goal_value_cols and args.value_col not in df.columns:
        raise ValueError(
            "Encoding profile needs goal-specific value columns "
            f"{sorted(GOAL_VALUE_COLS.values())}, or fallback --value-col {args.value_col!r}. "
            f"Missing goal-specific columns: {missing_goal_value_cols}"
        )

    df, residual_confound_cols = standardize_confounds_within_subject(df, args.confounds)
    beta_z_col = "vmpfc_beta__encoding_z"
    df[beta_z_col] = df.groupby("subject_id")["vmpfc_beta"].transform(zscore)

    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", "outcome_onset_time"]
        if col in df.columns
    ]
    df = df.sort_values(sort_cols)

    for (subject_id, block_num), block_df in df.groupby(["subject_id", "block_num"]):
        block_df = block_df.dropna(subset=["goal_selected"]).reset_index(drop=True)
        for switch_idx in range(1, len(block_df)):
            old_goal = block_df.loc[switch_idx - 1, "goal_selected"]
            new_goal = block_df.loc[switch_idx, "goal_selected"]
            if old_goal == new_goal:
                continue

            counts["candidate_switches"] += 1
            if args.exclude_completion_switches:
                progress_col = GOAL_PROGRESS_POST.get(old_goal)
                if progress_col in block_df.columns:
                    completed = (
                        pd.to_numeric(block_df.loc[switch_idx - 1, progress_col], errors="coerce")
                        >= args.completion_progress
                    )
                    if bool(completed):
                        counts["completion_excluded"] += 1
                        continue

            counts["kept_switches"] += 1
            event_id = f"{subject_id}_{block_num}_{switch_idx}"

            for lag in range(1, args.max_pre + 1):
                row_idx = switch_idx - lag
                if row_idx < 0 or block_df.loc[row_idx, "goal_selected"] != old_goal:
                    break
                row = block_df.loc[row_idx]
                value_col = GOAL_VALUE_COLS.get(old_goal, args.value_col)
                if value_col not in block_df.columns:
                    value_col = args.value_col
                out = {
                    "subject_id": subject_id,
                    "run_num": row.get("run_num", np.nan),
                    "block_num": block_num,
                    "switch_event": event_id,
                    "phase": "before_switch",
                    "trial_index": -lag,
                    "goal": old_goal,
                    "vmpfc_beta": row[beta_z_col],
                    "momentum_value": row[value_col],
                    "momentum_value_col": value_col,
                }
                for original_col, z_col in zip(args.confounds, residual_confound_cols):
                    out[original_col] = row[z_col]
                if np.isfinite(out["vmpfc_beta"]) and np.isfinite(out["momentum_value"]):
                    rows.append(out)

            for lag in range(1, args.max_post + 1):
                row_idx = switch_idx + lag - 1
                if row_idx >= len(block_df) or block_df.loc[row_idx, "goal_selected"] != new_goal:
                    break
                row = block_df.loc[row_idx]
                value_col = GOAL_VALUE_COLS.get(new_goal, args.value_col)
                if value_col not in block_df.columns:
                    value_col = args.value_col
                out = {
                    "subject_id": subject_id,
                    "run_num": row.get("run_num", np.nan),
                    "block_num": block_num,
                    "switch_event": event_id,
                    "phase": "after_switch",
                    "trial_index": lag,
                    "goal": new_goal,
                    "vmpfc_beta": row[beta_z_col],
                    "momentum_value": row[value_col],
                    "momentum_value_col": value_col,
                }
                for original_col, z_col in zip(args.confounds, residual_confound_cols):
                    out[original_col] = row[z_col]
                if np.isfinite(out["vmpfc_beta"]) and np.isfinite(out["momentum_value"]):
                    rows.append(out)

    aligned = pd.DataFrame(rows)
    if aligned.empty:
        raise RuntimeError("No switch-aligned encoding rows were created.")
    aligned["momentum_value_raw"] = aligned["momentum_value"]
    aligned["momentum_value"] = aligned.groupby("subject_id")["momentum_value"].transform(zscore)
    return aligned, counts


def fit_lag_encoding(df, args):
    rows = []
    predictors = ["momentum_value", *args.confounds]
    for (phase, trial_index), lag_df in df.groupby(["phase", "trial_index"]):
        lag_df = lag_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["vmpfc_beta", *predictors, "subject_id"]
        )
        n_subjects = lag_df["subject_id"].nunique()
        n_events = lag_df["switch_event"].nunique()
        if n_events < args.min_encoding_events or n_subjects < args.min_encoding_subjects:
            rows.append(
                {
                    "phase": phase,
                    "trial_index": trial_index,
                    "momentum_beta": np.nan,
                    "momentum_beta_sem": np.nan,
                    "n_events": n_events,
                    "n_subjects": n_subjects,
                    "status": "too_few_observations",
                }
            )
            continue

        subject_dummies = pd.get_dummies(
            lag_df["subject_id"].astype(str),
            prefix="subject",
            drop_first=True,
            dtype=float,
        )
        x = pd.concat(
            [
                pd.Series(1.0, index=lag_df.index, name="intercept"),
                lag_df[predictors].astype(float),
                subject_dummies,
            ],
            axis=1,
        )
        y = lag_df["vmpfc_beta"].astype(float).to_numpy()
        x_mat = x.to_numpy(dtype=float)
        if x_mat.shape[0] <= x_mat.shape[1] + 1:
            status = "underdetermined"
            beta = np.nan
            beta_sem = np.nan
        else:
            coef, _, rank, _ = np.linalg.lstsq(x_mat, y, rcond=None)
            y_hat = x_mat @ coef
            resid = y - y_hat
            dof = max(x_mat.shape[0] - rank, 1)
            sigma2 = float(np.sum(resid**2) / dof)
            xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
            coef_sem = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0))
            beta = float(coef[x.columns.get_loc("momentum_value")])
            beta_sem = float(coef_sem[x.columns.get_loc("momentum_value")])
            status = "ok"
        rows.append(
            {
                "phase": phase,
                "trial_index": trial_index,
                "momentum_beta": beta,
                "momentum_beta_sem": beta_sem,
                "n_events": n_events,
                "n_subjects": n_subjects,
                "status": status,
            }
        )
    return pd.DataFrame(rows).sort_values(["phase", "trial_index"])


def plot_encoding_profile(summary, counts, args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    styles = {
        "before_switch": ("#D55E00", "momentum encoding before switch"),
        "after_switch": ("#0072B2", "momentum encoding after switch"),
    }
    for phase in ["before_switch", "after_switch"]:
        color, label = styles[phase]
        sub = summary[(summary["phase"] == phase) & (summary["status"] == "ok")].sort_values(
            "trial_index"
        )
        if args.min_events > 1:
            sub = sub[sub["n_events"] >= args.min_events]
        x = sub["trial_index"].to_numpy()
        y = sub["momentum_beta"].to_numpy()
        se = sub["momentum_beta_sem"].to_numpy()
        ax.plot(x, y, color=color, lw=3, label=label)
        ax.fill_between(x, y - se, y + se, color=color, alpha=0.17, linewidth=0)

    ax.axvline(0, color="0.65", lw=1.4)
    ax.axhline(0, color="0.2", lw=0.9, alpha=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Trials from goal switch")
    ax.set_ylabel("vmPFC momentum-value encoding coefficient")
    ax.set_xticks([-args.max_pre, -6, -4, -2, 1, 2, 4, 6, args.max_post])
    title = f"{args.roi} {args.epoch} momentum encoding around goal switches"
    if args.exclude_completion_switches:
        title += "\nexcluding goal-completion switches"
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    stem = args.outdir / args.output_stem
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {stem.with_suffix('.png')}")
    print(f"Wrote {stem.with_suffix('.pdf')}")
    print(f"Switch counts: {counts}")


def switch_interval_activation_rows(merged, args):
    rows = []
    counts = {
        "candidate_intervals": 0,
        "edge_intervals_excluded": 0,
        "short_intervals_excluded": 0,
        "kept_intervals": 0,
    }
    df = merged.copy()
    df["vmpfc_beta_z"] = df.groupby("subject_id")["vmpfc_beta"].transform(zscore)
    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", "outcome_onset_time"]
        if col in df.columns
    ]
    df = df.sort_values(sort_cols)

    for (subject_id, block_num), block_df in df.groupby(["subject_id", "block_num"]):
        block_df = block_df.dropna(subset=["goal_selected"]).reset_index(drop=True)
        if block_df.empty:
            continue
        streak_id = block_df["goal_selected"].ne(block_df["goal_selected"].shift()).cumsum()
        intervals = list(block_df.groupby(streak_id))
        for interval_idx, (_, interval_df) in enumerate(intervals):
            counts["candidate_intervals"] += 1
            if args.bounded_intervals and (interval_idx == 0 or interval_idx == len(intervals) - 1):
                counts["edge_intervals_excluded"] += 1
                continue
            if len(interval_df) < args.min_interval_len:
                counts["short_intervals_excluded"] += 1
                continue

            counts["kept_intervals"] += 1
            interval_df = interval_df.reset_index(drop=True)
            interval_id = f"{subject_id}_{block_num}_{interval_idx}"
            denom = max(len(interval_df) - 1, 1)
            for trial_in_interval, row in interval_df.iterrows():
                goal = row["goal_selected"]
                value_col = GOAL_VALUE_COLS.get(goal, args.value_col)
                if value_col not in interval_df.columns:
                    value_col = args.value_col
                position = trial_in_interval / denom
                bin_idx = min(int(position * args.interval_bins), args.interval_bins - 1) + 1
                model_value = pd.to_numeric(row.get(value_col), errors="coerce")
                beta_z = pd.to_numeric(row.get("vmpfc_beta_z"), errors="coerce")
                if not np.isfinite(model_value) or not np.isfinite(beta_z):
                    continue
                out = {
                    "subject_id": subject_id,
                    "run_num": row.get("run_num", np.nan),
                    "block_num": block_num,
                    "interval_id": interval_id,
                    "goal": goal,
                    "interval_length": len(interval_df),
                    "trial_in_interval": trial_in_interval,
                    "interval_position": position,
                    "interval_bin": bin_idx,
                    "momentum_value": model_value,
                    "momentum_value_col": value_col,
                    "vmpfc_beta_z": beta_z,
                }
                for confound in args.interval_test_confounds:
                    out[confound] = row.get(confound, np.nan)
                rows.append(out)

    interval_rows = pd.DataFrame(rows)
    if interval_rows.empty:
        raise RuntimeError("No normalized interval rows were created.")
    interval_rows["momentum_value_z"] = interval_rows.groupby("subject_id")[
        "momentum_value"
    ].transform(zscore)
    return interval_rows, counts


def summarize_interval_profile(interval_rows):
    subject_bin = (
        interval_rows.groupby(["subject_id", "interval_bin"], as_index=False)
        .agg(
            interval_position=("interval_position", "mean"),
            momentum_value_z=("momentum_value_z", "mean"),
            vmpfc_beta_z=("vmpfc_beta_z", "mean"),
            n_trials=("interval_id", "size"),
            n_intervals=("interval_id", "nunique"),
        )
    )
    summary = (
        subject_bin.groupby("interval_bin", as_index=False)
        .agg(
            interval_position=("interval_position", "mean"),
            momentum_mean=("momentum_value_z", "mean"),
            momentum_sem=("momentum_value_z", sem),
            vmpfc_mean=("vmpfc_beta_z", "mean"),
            vmpfc_sem=("vmpfc_beta_z", sem),
            n_subjects=("subject_id", "nunique"),
            n_trials=("n_trials", "sum"),
            n_intervals=("n_intervals", "sum"),
        )
        .sort_values("interval_bin")
    )
    return subject_bin, summary


def interval_trend_tests(interval_rows, args):
    tests = []
    specs = [("unadjusted", [])]
    if args.interval_test_confounds:
        specs.append(("confound_adjusted", args.interval_test_confounds))

    for label, confounds in specs:
        cols = ["vmpfc_beta_z", "interval_position", "subject_id", *confounds]
        df = interval_rows.replace([np.inf, -np.inf], np.nan).dropna(subset=cols).copy()
        n_subjects = df["subject_id"].nunique()
        n_trials = len(df)
        if n_subjects < args.min_encoding_subjects or n_trials < args.min_encoding_events:
            tests.append(
                {
                    "model": label,
                    "interval_position_beta": np.nan,
                    "interval_position_sem": np.nan,
                    "t": np.nan,
                    "n_subjects": n_subjects,
                    "n_trials": n_trials,
                    "status": "too_few_observations",
                }
            )
            continue

        if confounds:
            df, confound_cols = standardize_confounds_within_subject(df, confounds)
        else:
            confound_cols = []
        subject_dummies = pd.get_dummies(
            df["subject_id"].astype(str),
            prefix="subject",
            drop_first=True,
            dtype=float,
        )
        x = pd.concat(
            [
                pd.Series(1.0, index=df.index, name="intercept"),
                df[["interval_position"]].astype(float),
                df[confound_cols].astype(float),
                subject_dummies,
            ],
            axis=1,
        )
        y = df["vmpfc_beta_z"].astype(float).to_numpy()
        x_mat = x.to_numpy(dtype=float)
        coef, _, rank, _ = np.linalg.lstsq(x_mat, y, rcond=None)
        y_hat = x_mat @ coef
        resid = y - y_hat
        dof = max(x_mat.shape[0] - rank, 1)
        sigma2 = float(np.sum(resid**2) / dof)
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        coef_sem = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0))
        beta_idx = x.columns.get_loc("interval_position")
        beta = float(coef[beta_idx])
        beta_sem = float(coef_sem[beta_idx])
        tests.append(
            {
                "model": label,
                "interval_position_beta": beta,
                "interval_position_sem": beta_sem,
                "t": beta / beta_sem if beta_sem > 0 else np.nan,
                "n_subjects": n_subjects,
                "n_trials": n_trials,
                "status": "ok",
            }
        )
    return pd.DataFrame(tests)


def plot_interval_activation_profile(summary, counts, tests, args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), sharex=True)
    x = summary["interval_bin"].to_numpy()

    axes[0].plot(x, summary["momentum_mean"], color="#0072B2", lw=3)
    axes[0].fill_between(
        x,
        (summary["momentum_mean"] - summary["momentum_sem"]).to_numpy(),
        (summary["momentum_mean"] + summary["momentum_sem"]).to_numpy(),
        color="#0072B2",
        alpha=0.18,
        linewidth=0,
    )
    axes[0].set_title("Momentum model value")
    axes[0].set_ylabel("Momentum value (subject z)")

    axes[1].plot(x, summary["vmpfc_mean"], color="#D55E00", lw=3)
    axes[1].fill_between(
        x,
        (summary["vmpfc_mean"] - summary["vmpfc_sem"]).to_numpy(),
        (summary["vmpfc_mean"] + summary["vmpfc_sem"]).to_numpy(),
        color="#D55E00",
        alpha=0.18,
        linewidth=0,
    )
    axes[1].set_title("vmPFC outcome activity")
    axes[1].set_ylabel("vmPFC beta (subject z)")

    for ax in axes:
        ax.axhline(0, color="0.2", lw=0.9, alpha=0.6)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Normalized goal-streak interval bin")
        ax.set_xticks([1, 2, 4, 6, 8, args.interval_bins])
        ax.set_xlim(1, args.interval_bins)

    ok = tests[tests["model"] == "unadjusted"]
    subtitle = ""
    if not ok.empty and ok.iloc[0]["status"] == "ok":
        subtitle = (
            f"vmPFC interval-position beta = {ok.iloc[0]['interval_position_beta']:.3f}, "
            f"t = {ok.iloc[0]['t']:.2f}"
        )
    fig.suptitle(
        "Normalized switch-to-switch goal-streak intervals"
        + (f"\n{subtitle}" if subtitle else ""),
        y=1.04,
        fontsize=15,
    )
    fig.tight_layout()
    stem = args.outdir / args.output_stem
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {stem.with_suffix('.png')}")
    print(f"Wrote {stem.with_suffix('.pdf')}")
    print(f"Interval counts: {counts}")


def design_time_to_scan_index(design, onset_s, tr=1.12):
    try:
        frame_times = pd.to_numeric(pd.Index(design.index), errors="coerce").to_numpy(dtype=float)
    except Exception:
        frame_times = np.array([], dtype=float)
    if len(frame_times) == len(design) and np.all(np.isfinite(frame_times)):
        return int(np.argmin(np.abs(frame_times - onset_s)))
    return int(np.clip(np.rint(onset_s / tr), 0, len(design) - 1))


# Derive the target regressor's fitted contribution from a saved design and GLM.
def run_value_component(subject_id, run, args, neural_cache, design_cache):
    event_name = event_name_for_model(args.model_name, args.event_prefix)
    run_data = build_run_data(
        subject_id,
        run,
        event_name,
        args.epoch,
        args.target_regressor,
        neural_cache,
        design_cache,
    )
    x_res = run_data["x"][:, 0]
    y_res = run_data["y"]
    x_res_z = zscore_within_run(x_res)
    design = np.column_stack([np.ones(len(x_res_z)), x_res_z])
    beta_hat = np.linalg.lstsq(design, y_res, rcond=None)[0]
    value_component = beta_hat[1] * x_res_z
    return {
        **run_data,
        "x_res": x_res,
        "x_res_z": x_res_z,
        "y_res": y_res,
        "run_intercept": float(beta_hat[0]),
        "run_slope": float(beta_hat[1]),
        "value_related_vmpfc": value_component,
    }


def extract_value_component_trials(args):
    model = load_model_table(args)
    neural_cache = VmpfcRunCache(
        space=args.space,
        roi_name=args.roi,
        roi_radius=args.roi_radius,
        cache_dir=args.tr_cache_dir,
    )
    design_cache = DesignMatrixCache(smoothing=args.smoothing, require_glm=False)
    trial_rows = []
    run_rows = []
    allow_missing = not args.strict

    for subject_id in args.subjects:
        subject_model = model[model["subject_id"] == subject_id].copy()
        if subject_model.empty:
            print(f"[skip] subject {subject_id}: no model rows")
            continue
        if args.verbose:
            print(f"[subject] {subject_id}", flush=True)
        for run in args.runs:
            run_model = subject_model[subject_model["run_num"] == run].copy()
            if run_model.empty:
                continue
            if args.verbose:
                print(f"  [run {run}] loading design/vmPFC and computing value component...", flush=True)
            try:
                component = run_value_component(
                    subject_id, run, args, neural_cache, design_cache
                )
                design_matrix = design_cache.get(
                    subject_id,
                    run,
                    event_name_for_model(args.model_name, args.event_prefix),
                )
                run_start = get_run_start_time(subject_id, run)
            except Exception as exc:
                if allow_missing:
                    print(f"[skip] subject {subject_id} run {run}: {exc}")
                    continue
                raise

            run_rows.append(
                {
                    "subject_id": subject_id,
                    "run_num": run,
                    "model_name": args.model_name,
                    "event_name": event_name_for_model(args.model_name, args.event_prefix),
                    "target_regressor": args.target_regressor,
                    "epoch": args.epoch,
                    "run_slope": component["run_slope"],
                    "run_intercept": component["run_intercept"],
                    "n_scans": len(component["y_res"]),
                    "n_voxels": component["n_voxels"],
                }
            )
            if args.verbose:
                print(
                    f"  [ok run {run}] slope={component['run_slope']:.4f}, "
                    f"trials={len(run_model)}, scans={len(component['y_res'])}",
                    flush=True,
                )

            for _, trial in run_model.iterrows():
                onset_abs = pd.to_numeric(trial.get(f"{args.epoch}_onset_time"), errors="coerce")
                if not np.isfinite(onset_abs):
                    continue
                onset_s = float(onset_abs - run_start)
                scan_idx = design_time_to_scan_index(design_matrix, onset_s, tr=args.tr)
                row = trial.to_dict()
                row.update(
                    {
                        "scan_idx": scan_idx,
                        "event_onset_run_s": onset_s,
                        "x_res": component["x_res"][scan_idx],
                        "x_res_z": component["x_res_z"][scan_idx],
                        "y_res": component["y_res"][scan_idx],
                        "run_slope": component["run_slope"],
                        "run_intercept": component["run_intercept"],
                        "value_related_vmpfc": component["value_related_vmpfc"][scan_idx],
                    }
                )
                trial_rows.append(row)

    if not trial_rows:
        raise RuntimeError("No value-related vmPFC trial rows were created.")
    return pd.DataFrame(trial_rows), pd.DataFrame(run_rows)


def switch_aligned_scalar_rows(df, value_col, args):
    rows = []
    counts = {"candidate_switches": 0, "completion_excluded": 0, "kept_switches": 0}
    sort_cols = [
        col
        for col in ["subject_id", "run_num", "block_num", "trial_num", "outcome_onset_time"]
        if col in df.columns
    ]
    df = df.sort_values(sort_cols)
    for (subject_id, block_num), block_df in df.groupby(["subject_id", "block_num"]):
        block_df = block_df.dropna(subset=["goal_selected"]).reset_index(drop=True)
        for switch_idx in range(1, len(block_df)):
            old_goal = block_df.loc[switch_idx - 1, "goal_selected"]
            new_goal = block_df.loc[switch_idx, "goal_selected"]
            if old_goal == new_goal:
                continue
            counts["candidate_switches"] += 1
            if args.exclude_completion_switches:
                progress_col = GOAL_PROGRESS_POST.get(old_goal)
                if progress_col in block_df.columns:
                    completed = (
                        pd.to_numeric(block_df.loc[switch_idx - 1, progress_col], errors="coerce")
                        >= args.completion_progress
                    )
                    if bool(completed):
                        counts["completion_excluded"] += 1
                        continue
            counts["kept_switches"] += 1
            event_id = f"{subject_id}_{block_num}_{switch_idx}"
            for lag in range(1, args.max_pre + 1):
                row_idx = switch_idx - lag
                if row_idx < 0 or block_df.loc[row_idx, "goal_selected"] != old_goal:
                    break
                value = pd.to_numeric(block_df.loc[row_idx, value_col], errors="coerce")
                if np.isfinite(value):
                    rows.append(
                        {
                            "subject_id": subject_id,
                            "block_num": block_num,
                            "switch_event": event_id,
                            "phase": "before_switch",
                            "trial_index": -lag,
                            "goal": old_goal,
                            "value": float(value),
                        }
                    )
            for lag in range(1, args.max_post + 1):
                row_idx = switch_idx + lag - 1
                if row_idx >= len(block_df) or block_df.loc[row_idx, "goal_selected"] != new_goal:
                    break
                value = pd.to_numeric(block_df.loc[row_idx, value_col], errors="coerce")
                if np.isfinite(value):
                    rows.append(
                        {
                            "subject_id": subject_id,
                            "block_num": block_num,
                            "switch_event": event_id,
                            "phase": "after_switch",
                            "trial_index": lag,
                            "goal": new_goal,
                            "value": float(value),
                        }
                    )
    aligned = pd.DataFrame(rows)
    if aligned.empty:
        raise RuntimeError(f"No switch-aligned rows were created for {value_col}.")
    return aligned, counts


def summarize_value_component(aligned, weight_by):
    if weight_by == "event":
        return (
            aligned.groupby(["phase", "trial_index"], as_index=False)
            .agg(
                mean=("value", "mean"),
                sem=("value", sem),
                n_subjects=("subject_id", "nunique"),
                n_events=("switch_event", "nunique"),
            )
            .sort_values(["phase", "trial_index"])
        )
    subject_means = (
        aligned.groupby(["subject_id", "phase", "trial_index"], as_index=False)
        .agg(value=("value", "mean"), n_events=("switch_event", "nunique"))
    )
    event_counts = (
        aligned.groupby(["phase", "trial_index"], as_index=False)
        .agg(n_events=("switch_event", "nunique"))
    )
    return (
        subject_means.groupby(["phase", "trial_index"], as_index=False)
        .agg(
            mean=("value", "mean"),
            sem=("value", sem),
            n_subjects=("subject_id", "nunique"),
        )
        .merge(event_counts, on=["phase", "trial_index"], how="left")
        .sort_values(["phase", "trial_index"])
    )


def plot_value_component_profile(summary, counts, args):
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    styles = {
        "before_switch": ("#D55E00", "value-related vmPFC before switch"),
        "after_switch": ("#0072B2", "value-related vmPFC after switch"),
    }
    for phase in ["before_switch", "after_switch"]:
        color, label = styles[phase]
        sub = summary[summary["phase"] == phase].sort_values("trial_index")
        if args.min_events > 1:
            sub = sub[sub["n_events"] >= args.min_events]
        x = sub["trial_index"].to_numpy()
        y = sub["mean"].to_numpy()
        se = sub["sem"].to_numpy()
        ax.plot(x, y, color=color, lw=3, label=label)
        ax.fill_between(x, y - se, y + se, color=color, alpha=0.17, linewidth=0)

    ax.axvline(0, color="0.65", lw=1.4)
    ax.axhline(0, color="0.2", lw=0.9, alpha=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Trials from goal switch")
    ax.set_ylabel("Value-related vmPFC component")
    ax.set_xticks([-args.max_pre, -6, -4, -2, 1, 2, 4, 6, args.max_post])
    title = (
        f"{args.roi} {args.model_name} {args.target_regressor} value-related component"
        f"\nat {args.epoch} onset"
    )
    if args.exclude_completion_switches:
        title += ", excluding completion switches"
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    stem = args.outdir / args.output_stem
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {stem.with_suffix('.png')}")
    print(f"Wrote {stem.with_suffix('.pdf')}")
    print(f"Switch counts: {counts}")


def summarize_aligned(aligned, weight_by):
    if weight_by == "event":
        summary = (
            aligned.groupby(["phase", "trial_index"], as_index=False)
            .agg(
                beta_mean=("beta", "mean"),
                beta_sem=("beta", sem),
                n_subjects=("subject_id", "nunique"),
                n_events=("switch_event", "nunique"),
            )
            .sort_values(["phase", "trial_index"])
        )
        return summary

    subject_means = (
        aligned.groupby(["subject_id", "phase", "trial_index"], as_index=False)
        .agg(beta=("beta", "mean"), n_events=("switch_event", "nunique"))
    )
    event_counts = (
        aligned.groupby(["phase", "trial_index"], as_index=False)
        .agg(n_events=("switch_event", "nunique"))
    )
    summary = (
        subject_means.groupby(["phase", "trial_index"], as_index=False)
        .agg(
            beta_mean=("beta", "mean"),
            beta_sem=("beta", sem),
            n_subjects=("subject_id", "nunique"),
        )
        .merge(event_counts, on=["phase", "trial_index"], how="left")
        .sort_values(["phase", "trial_index"])
    )
    return summary


def plot_profile(summary, counts, args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    styles = {
        "before_switch": ("#D55E00", "vmPFC beta before switch"),
        "after_switch": ("#0072B2", "vmPFC beta after switch"),
    }
    for phase in ["before_switch", "after_switch"]:
        color, label = styles[phase]
        sub = summary[summary["phase"] == phase].sort_values("trial_index")
        if args.min_events > 1:
            sub = sub[sub["n_events"] >= args.min_events]
        x = sub["trial_index"].to_numpy()
        y = sub["beta_mean"].to_numpy()
        se = sub["beta_sem"].to_numpy()
        ax.plot(x, y, color=color, lw=3, label=label)
        ax.fill_between(x, y - se, y + se, color=color, alpha=0.17, linewidth=0)

    ax.axvline(0, color="0.65", lw=1.4)
    ax.axhline(0, color="0.2", lw=0.9, alpha=0.6)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Trials from goal switch")
    ax.set_ylabel(args.ylabel)
    ax.set_xticks([-args.max_pre, -6, -4, -2, 1, 2, 4, 6, args.max_post])
    title = f"{args.roi} residualized {args.epoch} beta around goal switches"
    if args.exclude_completion_switches:
        title += "\nexcluding goal-completion switches"
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    stem = args.outdir / args.output_stem
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {stem.with_suffix('.png')}")
    print(f"Wrote {stem.with_suffix('.pdf')}")
    print(f"Switch counts: {counts}")


def plot_from_cache(beta_csv, args):
    merged = merge_beta_model(beta_csv, args)
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.outdir / args.output_stem
    merged.to_csv(stem.with_name(stem.name + "_merged_trials.csv"), index=False)
    pd.DataFrame({"confound": args.confounds}).to_csv(
        stem.with_name(stem.name + "_confounds.csv"), index=False
    )

    if args.profile_type == "interval_activation":
        interval_rows, counts = switch_interval_activation_rows(merged, args)
        subject_bin, summary = summarize_interval_profile(interval_rows)
        tests = interval_trend_tests(interval_rows, args)
        interval_rows.to_csv(stem.with_name(stem.name + "_interval_rows.csv"), index=False)
        subject_bin.to_csv(stem.with_name(stem.name + "_subject_bins.csv"), index=False)
        summary.to_csv(stem.with_name(stem.name + "_summary.csv"), index=False)
        tests.to_csv(stem.with_name(stem.name + "_trend_tests.csv"), index=False)
        pd.DataFrame([counts]).to_csv(stem.with_name(stem.name + "_interval_counts.csv"), index=False)
        plot_interval_activation_profile(summary, counts, tests, args)
        return summary

    if args.profile_type == "encoding":
        aligned, counts = switch_aligned_encoding_rows(merged, args)
        summary = fit_lag_encoding(aligned, args)
        aligned.to_csv(stem.with_name(stem.name + "_encoding_events.csv"), index=False)
        summary.to_csv(stem.with_name(stem.name + "_encoding_summary.csv"), index=False)
        pd.DataFrame([counts]).to_csv(stem.with_name(stem.name + "_switch_counts.csv"), index=False)
        plot_encoding_profile(summary, counts, args)
        return summary

    merged, beta_col = add_processed_beta(merged, args)
    aligned, counts = switch_aligned_beta_rows(merged, beta_col, args)
    summary = summarize_aligned(aligned, args.weight_by)

    aligned.to_csv(stem.with_name(stem.name + "_events.csv"), index=False)
    summary.to_csv(stem.with_name(stem.name + "_summary.csv"), index=False)
    pd.DataFrame([counts]).to_csv(stem.with_name(stem.name + "_switch_counts.csv"), index=False)
    diagnostic = (
        aligned.groupby(["phase", "trial_index"], as_index=False)
        .agg(
            n_events=("switch_event", "nunique"),
            n_subjects=("subject_id", "nunique"),
            beta_min=("beta", "min"),
            beta_max=("beta", "max"),
            beta_sd=("beta", "std"),
        )
        .sort_values(["phase", "trial_index"])
    )
    diagnostic.to_csv(stem.with_name(stem.name + "_diagnostics.csv"), index=False)
    plot_profile(summary, counts, args)
    return summary


def plot_value_component_from_designs(args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.outdir / args.output_stem
    trial_rows, run_summary = extract_value_component_trials(args)
    aligned, counts = switch_aligned_scalar_rows(trial_rows, "value_related_vmpfc", args)
    summary = summarize_value_component(aligned, args.weight_by)

    trial_rows.to_csv(stem.with_name(stem.name + "_trial_components.csv"), index=False)
    run_summary.to_csv(stem.with_name(stem.name + "_run_slopes.csv"), index=False)
    aligned.to_csv(stem.with_name(stem.name + "_events.csv"), index=False)
    summary.to_csv(stem.with_name(stem.name + "_summary.csv"), index=False)
    pd.DataFrame([counts]).to_csv(stem.with_name(stem.name + "_switch_counts.csv"), index=False)
    plot_value_component_profile(summary, counts, args)
    return summary


# Cache ROI signals at scan resolution for later event-aligned timecourse plots.
def precompute_tr_cache(args):

    from figure4a_cache import Figure4ARunCache

    neural_cache = Figure4ARunCache(
        space=args.space,
        roi_name=args.roi,
        roi_radius=args.roi_radius,
        cache_dir=args.tr_cache_dir,
    )
    rows = []
    for subject_id in args.subjects:
        if args.verbose:
            print(f"[subject] {subject_id}", flush=True)
        for run in args.runs:
            try:
                y, n_voxels = neural_cache.get(subject_id, run)
            except Exception as exc:
                if args.strict:
                    raise
                print(f"[skip] subject {subject_id} run {run}: {exc}", flush=True)
                continue
            cache_path = neural_cache.cache_path(subject_id, run)
            rows.append(
                {
                    "subject_id": subject_id,
                    "run_num": run,
                    "n_scans": len(y),
                    "n_voxels": n_voxels,
                    "cache_path": str(cache_path) if cache_path is not None else "",
                }
            )
            print(
                f"  [ok run {run}] scans={len(y)}, voxels={n_voxels}, cache={cache_path}",
                flush=True,
            )
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.outdir / args.output_stem
    summary = pd.DataFrame(rows)
    summary.to_csv(stem.with_name(stem.name + "_tr_cache_summary.csv"), index=False)
    print(f"Wrote {stem.with_name(stem.name + '_tr_cache_summary.csv')}")
    return summary


# Combine participant component files only after the per-participant extraction jobs finish.
def combine_value_component_subjects(args):
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.outdir / args.output_stem
    pattern = args.component_glob or f"{stem.name}_sub-*_trial_components.csv"
    paths = sorted(args.outdir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No subject component CSVs found in {args.outdir} with pattern {pattern}")
    print(f"[combine] found {len(paths)} subject component CSVs", flush=True)
    trial_rows = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    aligned, counts = switch_aligned_scalar_rows(trial_rows, "value_related_vmpfc", args)
    summary = summarize_value_component(aligned, args.weight_by)
    trial_rows.to_csv(stem.with_name(stem.name + "_trial_components.csv"), index=False)
    aligned.to_csv(stem.with_name(stem.name + "_events.csv"), index=False)
    summary.to_csv(stem.with_name(stem.name + "_summary.csv"), index=False)
    pd.DataFrame([counts]).to_csv(stem.with_name(stem.name + "_switch_counts.csv"), index=False)
    plot_value_component_profile(summary, counts, args)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract/cache central-vmPFC trial betas and plot switch-aligned beta profiles."
    )
    parser.add_argument("--extract", action="store_true", help="Extract vmPFC betas from beta-series maps.")
    parser.add_argument("--plot", action="store_true", help="Plot switch-aligned profile from cached betas.")
    parser.add_argument("--subjects", type=int, nargs="*", default=list(ACTIVE_PREPROCESSED))
    parser.add_argument("--runs", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--epoch", choices=sorted(EPOCH_TO_LABEL), default="outcome")
    parser.add_argument("--beta-event", default="beta_series_goal_action_current_outcome")
    parser.add_argument("--series-type", choices=["lsa", "lss"], default="lsa")
    parser.add_argument("--space", default="MNI")
    parser.add_argument("--roi", default="central_vmpfc")
    parser.add_argument("--roi-radius", type=float, default=5.0)
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--beta-cache", type=Path, default=None, help="Existing or desired trialwise beta cache CSV.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing beta cache during extraction.")
    parser.add_argument("--strict", action="store_true", help="Fail on missing beta files instead of skipping.")
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print subject/run progress messages.",
    )

    parser.add_argument("--model-csv", type=Path, default=Path("all_subjects_model_parameters_fmri.csv"))
    parser.add_argument(
        "--profile-type",
        choices=[
            "value_component",
            "combine_value_component",
            "precompute_tr_cache",
            "interval_activation",
            "encoding",
            "activation",
        ],
        default="value_component",
        help=(
            "value_component uses saved first-level design matrices to compute "
            "beta_hat * residualized target regressor and switch-align that "
            "value-related vmPFC component. combine_value_component combines "
            "per-subject component CSVs. precompute_tr_cache only extracts and "
            "caches run-wise vmPFC time series. interval_activation plots momentum "
            "value and vmPFC beta-series activation across normalized intervals. "
            "encoding fits lag-wise vmPFC_beta ~ momentum_value + confounds + "
            "subject effects. activation plots residualized vmPFC activation directly."
        ),
    )
    parser.add_argument("--model-name", default="momentum")
    parser.add_argument(
        "--event-prefix",
        default="composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance",
    )
    parser.add_argument("--target-regressor", default="chosen_goal_value")
    parser.add_argument("--smoothing", type=float, default=5)
    parser.add_argument("--tr", type=float, default=1.12)
    parser.add_argument(
        "--tr-cache-dir",
        type=Path,
        default=Path(CACHE_DIR) / "vmpfc_switch_profile" / "tr_timeseries",
    )
    parser.add_argument(
        "--component-glob",
        default=None,
        help=(
            "Glob pattern inside --outdir for --profile-type combine_value_component. "
            "Defaults to '<output-stem>_sub-*_trial_components.csv'."
        ),
    )
    parser.add_argument("--value-col", default="chosen_goal_value")
    parser.add_argument("--max-pre", type=int, default=8)
    parser.add_argument("--max-post", type=int, default=8)
    parser.add_argument("--weight-by", choices=["event", "subject"], default="event")
    parser.add_argument("--interval-bins", type=int, default=10)
    parser.add_argument("--min-interval-len", type=int, default=4)
    parser.add_argument("--bounded-intervals", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--interval-test-confounds",
        nargs="*",
        default=[],
        help=(
            "Optional robustness confounds for the interval-position trend test. "
            "The plotted vmPFC profile is not residualized."
        ),
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=0,
        help="Hide plotted lag bins with fewer than this many switch events. CSV outputs keep all bins.",
    )
    parser.add_argument("--exclude-completion-switches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--completion-progress", type=float, default=6.0)
    parser.add_argument("--min-encoding-events", type=int, default=20)
    parser.add_argument("--min-encoding-subjects", type=int, default=5)
    parser.add_argument(
        "--confounds",
        nargs="+",
        default=DEFAULT_CONFOUNDS,
        help=(
            "Required trialwise confounds regressed from vmPFC beta within subject "
            "before switch alignment. Defaults to the non-chosen-goal-value "
            "outcome modulators from "
            "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance: "
            f"{', '.join(DEFAULT_CONFOUNDS)}"
        ),
    )
    parser.add_argument("--zscore-subject", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ylabel", default="Residualized vmPFC beta (subject z)")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(FMRI_OUTPUTS) / "figures" / "vmpfc_switch_profile",
    )
    parser.add_argument(
        "--output-stem",
        default="central_vmpfc_outcome_value_component_switch_aligned",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.extract and not args.plot:
        args.extract = True
        args.plot = True

    beta_csv = args.beta_cache or (args.cache_dir / cache_filename(args))
    if args.profile_type == "value_component":
        if args.extract:
            print("[info] --extract is ignored for --profile-type value_component.")
        if args.plot or not args.extract:
            plot_value_component_from_designs(args)
        return
    if args.profile_type == "combine_value_component":
        combine_value_component_subjects(args)
        return
    if args.profile_type == "precompute_tr_cache":
        precompute_tr_cache(args)
        return

    if args.extract:
        beta_csv = extract_cache(args)
    if args.plot:
        if not beta_csv.exists():
            raise FileNotFoundError(
                f"Missing beta cache {beta_csv}. Run with --extract first, or pass --beta-cache."
            )
        plot_from_cache(beta_csv, args)


if __name__ == "__main__":
    main()
