# Control model retaining momentum-based goal valuation while overriding subgoal
# valuation/selection with a random policy.
from .momentum import Momentum
import numpy as np


class MomentumRandomSubgoal(Momentum):
    def __init__(self, params):
        super().__init__(params)

    def calculate_qvals_subgoals(self, goal):
        qvals = {'G': 0.25, 'S': 0.25, 'C': 0.25, 'M': 0.25}
        return qvals

    def choose_subgoal(self, goal):
        active_subgoals = []

        for subgoal in self.goal_progress[goal].keys():
            if self.goal_progress[goal][subgoal][0] < self.goal_progress[goal][subgoal][1]:
                active_subgoals.append(subgoal)

        if len(active_subgoals) == 0:
            subgoal_choice = np.random.choice(['G', 'S', 'C', 'M'])
        else:
            subgoal_choice = np.random.choice(active_subgoals)
        return subgoal_choice, -1, -1, -1
