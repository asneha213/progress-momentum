# Random-choice control implementing the common model interface for fitting and simulation
# comparisons.
from .model import Model
import numpy as np


class Random(Model):
    def __init__(self, params):
        super().__init__(params)
        self.alpha = params[0]
        self.beta_0 = params[1]
        self.beta_g = params[2]
        self.beta_a = params[3]

    def reset_card_probs(self):
        super().reset_card_probs()
        self.M = {
            'w': 0.5,
            'm': 0.5,
            'b': 0.5,
            's': 0.5,
        }

    def calculate_qvals_goals(self):
        qvals = {
            'SH': 0.5,
            'HO': 0.5,
            'BR': 0.5,
        }
        return qvals

    def choose_action(self, cards):
        return np.random.choice(cards), [0.33, 0.33, 0.33], \
            {'W': 0.33, 'M': 0.33, 'C': 0.33, 'S': 0.33}