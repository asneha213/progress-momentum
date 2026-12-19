# Table 2 results stage: join ROI beta caches to switching-rate caches by participant ID and
# calculate Pearson/Spearman correlations for the configured contrasts.
"""
correlate_individual_contrasts_with_switch_rates.py

Load cached individual contrast betas from get_individual_contrast_correlations.py
and correlate them with switch_rates_per_participant.npy.

Usage:
    python correlate_individual_contrasts_with_switch_rates.py
    python correlate_individual_contrasts_with_switch_rates.py <correlation_id>
    python correlate_individual_contrasts_with_switch_rates.py <event_name> <contrast_name> <roi_mask_name> [--save]
"""

import os
import re
import sys

import numpy as np
from scipy import stats

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../analysis/src")

from fmri_datautils import CACHE_DIR


SWITCH_RATES_FILE = "switch_rates_per_participant.npy"
DEFAULT_EVENT = "composite_goal_subgoal_events_at_goal_action_outcome_onset_with_switch_perseverance"

CORRELATION_SPECS = [
    {
        "id": "vmpfc_chosen_goal_value_goal",
        "region": "vmPFC",
        "contrast_label": "Chosen goal value",
        "epoch": "Goal",
        "event_name": DEFAULT_EVENT,
        "contrast_name": "chosen_goal_value_at_goal_onset_time",
        "roi_mask_name": "vmpfc_switch_contrast_switch",
    },
    {
        "id": "lateral_fp_alt_goal_value_goal",
        "region": "Lateral frontal pole",
        "contrast_label": "Alternate goal value",
        "epoch": "Goal",
        "event_name": DEFAULT_EVENT,
        "contrast_name": "alt_goal_value_at_goal_onset_time",
        "roi_mask_name": "fp_switch_contrast_switch",
    },
    {
        "id": "medial_fp_chosen_subgoal_value_goal",
        "region": "Medial frontal pole",
        "contrast_label": "Chosen subgoal value",
        "epoch": "Goal",
        "event_name": DEFAULT_EVENT,
        "contrast_name": "chosen_subgoal_value_at_goal_onset_time",
        "roi_mask_name": "Fp2_l",
    },
]


def _safe_cache_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def get_contrast_cache_dir(event_name, contrast_name, roi_mask_name, cache_dir=CACHE_DIR):
    return os.path.join(
        cache_dir,
        f"{_safe_cache_name(event_name)}_{_safe_cache_name(contrast_name)}_{_safe_cache_name(roi_mask_name)}",
    )


def load_contrast_cache(event_name, contrast_name, roi_mask_name, cache_dir=CACHE_DIR):
    contrast_cache_dir = get_contrast_cache_dir(
        event_name,
        contrast_name,
        roi_mask_name,
        cache_dir=cache_dir,
    )
    beta_path = os.path.join(contrast_cache_dir, "beta_values.npy")
    subject_path = os.path.join(contrast_cache_dir, "subject_ids.npy")

    if not os.path.exists(beta_path):
        raise FileNotFoundError(f"Missing cached beta values: {beta_path}")
    if not os.path.exists(subject_path):
        raise FileNotFoundError(f"Missing cached subject ids: {subject_path}")

    beta_values = np.load(beta_path)
    subject_ids = np.load(subject_path)

    return beta_values, subject_ids, contrast_cache_dir


def load_switch_rates(cache_dir=CACHE_DIR):
    switch_rates_path = os.path.join(cache_dir, SWITCH_RATES_FILE)
    if not os.path.exists(switch_rates_path):
        raise FileNotFoundError(
            f"Missing switch rates file: {switch_rates_path}. "
            "Run extract_switch_rates.py first."
        )
    return np.load(switch_rates_path, allow_pickle=True).item(), switch_rates_path


# Use finite pairs only and return undefined statistics when fewer than three observations
# remain.
def _correlate(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return {
            "n": int(np.sum(valid)),
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
        }

    pearson_r, pearson_p = stats.pearsonr(x[valid], y[valid])
    spearman_rho, spearman_p = stats.spearmanr(x[valid], y[valid])
    return {
        "n": int(np.sum(valid)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(spearman_p),
    }


# Look up each behavioral rate by the participant ID stored alongside its imaging beta.
def correlate_contrast_betas_with_switch_rates(
    event_name,
    contrast_name,
    roi_mask_name,
    cache_dir=CACHE_DIR,
    save=True,
):
    beta_values, subject_ids, contrast_cache_dir = load_contrast_cache(
        event_name,
        contrast_name,
        roi_mask_name,
        cache_dir=cache_dir,
    )
    switch_rates, switch_rates_path = load_switch_rates(cache_dir=cache_dir)

    aligned_subjects = []
    aligned_betas = []
    goal_switch_rates = []
    subgoal_switch_rates = []
    persistence_proportions = []

    for subject_id, beta in zip(subject_ids, beta_values):
        subject_id = int(subject_id)


        aligned_subjects.append(subject_id)
        aligned_betas.append(float(beta))
        goal_switch_rates.append(float(switch_rates[subject_id]["goal_switch_rate"]))
        subgoal_switch_rates.append(float(switch_rates[subject_id]["subgoal_switch_rate"]))
        persistence_proportions.append(float(switch_rates[subject_id]["persistence_proportion"]))

    aligned_subjects = np.asarray(aligned_subjects, dtype=int)
    aligned_betas = np.asarray(aligned_betas, dtype=float)
    goal_switch_rates = np.asarray(goal_switch_rates, dtype=float)
    subgoal_switch_rates = np.asarray(subgoal_switch_rates, dtype=float)
    persistence_proportions = np.asarray(persistence_proportions, dtype=float)

    results = {
        "event_name": event_name,
        "contrast_name": contrast_name,
        "roi_mask_name": roi_mask_name,
        "contrast_cache_dir": contrast_cache_dir,
        "switch_rates_path": switch_rates_path,
        "subject_ids": aligned_subjects,
        "beta_values": aligned_betas,
        "goal_switch_rates": goal_switch_rates,
        "subgoal_switch_rates": subgoal_switch_rates,
        "persistence_proportions": persistence_proportions,
        "goal_switch_correlation": _correlate(aligned_betas, goal_switch_rates),
        "subgoal_switch_correlation": _correlate(aligned_betas, subgoal_switch_rates),
        "persistence_proportion_correlation": _correlate(aligned_betas, persistence_proportions),
    }

    if save:
        out_path = os.path.join(contrast_cache_dir, "switch_rate_correlations.npy")
        np.save(out_path, results)
        results["output_path"] = out_path

    return results


def print_results(results):
    print(f"Contrast cache : {results['contrast_cache_dir']}")
    print(f"Switch rates   : {results['switch_rates_path']}")
    print(f"Subjects       : {len(results['subject_ids'])}")

    for label, key in [
        ("Goal switch", "goal_switch_correlation"),
        ("Subgoal switch", "subgoal_switch_correlation"),
        ("Persistence", "persistence_proportion_correlation"),
    ]:
        corr = results[key]
        print(
            f"{label:14s}: n={corr['n']} "
            f"Pearson r={corr['pearson_r']:.4f}, p={corr['pearson_p']:.4g}; "
            f"Spearman rho={corr['spearman_rho']:.4f}, p={corr['spearman_p']:.4g}"
        )

    if "output_path" in results:
        print(f"Saved results  : {results['output_path']}")


def print_available_correlations():
    print("Available cached correlation IDs:")
    for spec in CORRELATION_SPECS:
        print(
            f"  {spec['id']}: "
            f"{spec['region']}, {spec['contrast_label']}, {spec['epoch']}; "
            f"contrast={spec['contrast_name']}, roi={spec['roi_mask_name']}"
        )


def run_correlation_spec(spec, save=False):
    print("\n" + "=" * 80)
    print(f"Correlation ID : {spec['id']}")
    print(f"Region         : {spec['region']}")
    print(f"Contrast beta  : {spec['contrast_label']}")
    print(f"Task epoch     : {spec['epoch']}")
    print("=" * 80)
    results = correlate_contrast_betas_with_switch_rates(
        event_name=spec["event_name"],
        contrast_name=spec["contrast_name"],
        roi_mask_name=spec["roi_mask_name"],
        save=save,
    )
    print_results(results)
    return results


def run_all_correlation_specs(save=False):
    return [run_correlation_spec(spec, save=save) for spec in CORRELATION_SPECS]


def usage():
    return (
        "Usage:\n"
        "  python correlate_individual_contrasts_with_switch_rates.py\n"
        "  python correlate_individual_contrasts_with_switch_rates.py all\n"
        "  python correlate_individual_contrasts_with_switch_rates.py --list\n"
        "  python correlate_individual_contrasts_with_switch_rates.py <correlation_id>\n"
        "  python correlate_individual_contrasts_with_switch_rates.py "
        "<event_name> <contrast_name> <roi_mask_name> [--save]\n"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    save = "--save" in args
    args = [arg for arg in args if arg != "--save"]

    if not args or args[0] == "all":
        run_all_correlation_specs(save=save)
        raise SystemExit(0)

    if args[0] in ("--list", "list"):
        print_available_correlations()
        raise SystemExit(0)

    specs_by_id = {spec["id"]: spec for spec in CORRELATION_SPECS}
    if len(args) == 1 and args[0] in specs_by_id:
        run_correlation_spec(specs_by_id[args[0]], save=save)
        raise SystemExit(0)

    if len(args) < 3:
        raise SystemExit(usage())

    results = correlate_contrast_betas_with_switch_rates(
        event_name=args[0],
        contrast_name=args[1],
        roi_mask_name=args[2],
        save=save,
    )
    print_results(results)
