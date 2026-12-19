# Table 2 behavioral cache stage: save participant-keyed goal/subgoal switching rates. Use an
# explicit output path when the consumer expects the imaging cache rather than the behavioral
# cache.
"""
extract_switch_rates.py

Extracts goal and subgoal switching rates for every participant and saves the
result as a dict in a .npy file (loadable with np.load(..., allow_pickle=True)).

Output structure:
    {
        <subject_id>: {
            'goal_switch_rate':    float,
            'subgoal_switch_rate': float,
            'persistence_proportion': float,
        },
        ...
    }

Usage:
    python extract_switch_rates.py                        # default model, default output path
    python extract_switch_rates.py [model_name] [outfile] # optional overrides
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../analysis/src")

import numpy as np
import pandas as pd

from input_data import ACTIVE_PREPROCESSED
from create_model_parameter_df import ModelParameterDF
from datautils import CACHE_DIR


DEFAULT_MODEL  = 'momentum_learn_alt_goal'
DEFAULT_OUTFILE = 'switch_rates_per_participant.npy'


def get_switch_rates(subject_id: int, model_name: str) -> tuple[float, float, float]:
    """
    Compute goal and subgoal switch rates for one participant across all runs.

    Subgoal switch rate is computed over all trials (goal-switch trials included).
    The first trial of every run is always labelled as a switch and included.
    Persistence proportion is the proportion of non-initial trials where both
    the goal and subgoal stayed the same as the previous trial.

    Returns
    -------
    subgoal_switch_rate : float
    goal_switch_rate    : float
    persistence_proportion : float
    """
    run_dfs = []
    for run in range(1, 6):
        model_df = ModelParameterDF(subject_id, model_name, data_type='fmri')
        run_df   = model_df.create_df()
        run_df   = run_df[run_df["run_num"] == run].copy()


        goal_same             = run_df['goal_selected'] == run_df['goal_selected'].shift()
        run_df['goal_switch'] = goal_same.map({True: 0, False: 1})
        run_df.iloc[0, run_df.columns.get_loc('goal_switch')] = 1


        subgoal_same             = run_df['subgoal_selected'] == run_df['subgoal_selected'].shift()
        run_df['subgoal_switch'] = subgoal_same.map({True: 0, False: 1})
        run_df.iloc[0, run_df.columns.get_loc('subgoal_switch')] = 1


        run_df['persistence'] = (goal_same & subgoal_same).astype(float)
        run_df.iloc[0, run_df.columns.get_loc('persistence')] = np.nan

        run_dfs.append(run_df)

    combined = pd.concat(run_dfs, ignore_index=True)
    subgoal_switch_rate = float(combined['subgoal_switch'].mean(skipna=True))
    goal_switch_rate    = float(combined['goal_switch'].mean())
    persistence_proportion = float(combined['persistence'].mean(skipna=True))

    return subgoal_switch_rate, goal_switch_rate, persistence_proportion


def _cache_outfile(outfile: str) -> str:
    if os.path.dirname(outfile):
        return os.path.abspath(outfile)
    return os.path.abspath(os.path.join(CACHE_DIR, outfile))


def main(model_name: str = DEFAULT_MODEL, outfile: str = DEFAULT_OUTFILE) -> None:
    outfile = _cache_outfile(outfile)
    switch_rates: dict = {}

    print(f"Model     : {model_name}")
    print(f"Subjects  : {len(ACTIVE_PREPROCESSED)}")
    print(f"Output    : {outfile}\n")

    for subject_id in ACTIVE_PREPROCESSED:
        try:
            subgoal_rate, goal_rate, persistence_proportion = get_switch_rates(subject_id, model_name)
            switch_rates[subject_id] = {
                'goal_switch_rate':    goal_rate,
                'subgoal_switch_rate': subgoal_rate,
                'persistence_proportion': persistence_proportion,
            }
            print(
                f"  sub-{subject_id:03d}  goal={goal_rate:.4f}  "
                f"subgoal={subgoal_rate:.4f}  persistence={persistence_proportion:.4f}"
            )
        except Exception as exc:
            print(f"  sub-{subject_id:03d}  ERROR: {exc}")


    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    np.save(outfile, switch_rates)
    print(f"\n✓ Saved {len(switch_rates)} participants")
    print(f"Output file saved at: {outfile}")
    print(f"  Load with: data = np.load('{outfile}', allow_pickle=True).item()")


if __name__ == '__main__':
    _model   = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    _outfile = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTFILE
    main(_model, _outfile)
