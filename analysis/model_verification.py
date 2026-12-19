# Legacy model diagnostic for value/progress correlations. This script still uses the older
# models/behavior imports; its standalone entry point is not the main manuscript pipeline.
import pickle
import numpy as np
from models import get_model
from behavior import load_fmri_data, get_action_relevance_from_goal_progress


class ModelVerify:

    def __init__(self, model_name):
        self.model_name = model_name

    def get_subject_model_data(self, subject_id, run):
        model_names = ["prospective", "momentum", "td_persistence"]
        fits_models = []
        for model_name in model_names:
            model_data = pickle.load(open("results/" + model_name + "_0/" + str(subject_id) + ".pkl", "rb"))
            fits_models.append(model_data['fits'])
        best_model = model_names[np.argmin(fits_models)]
        best_model = "momentum"


        model_data = pickle.load(open("results/" + best_model + "_0/" + str(subject_id) + ".pkl", "rb"))


        params =list(model_data['params'].values())
        model = get_model(self.model_name, params)
        data = load_fmri_data(subject_id, run)
        model_res = model.run_model(data, model=True)
        return model_res, params

    def get_value_progress_correlation(self, subject_id, run):
        model_res, params = self.get_subject_model_data(subject_id, run)
        blocks = model_res['GoalSwitching']
        goal_values = []
        progress_fractions = []
        progress_fractions_pre = []
        current_goal_values = []
        alt_goal_values = []
        prev_goal = None
        for block_num in blocks:
            block = blocks[block_num]
            trial_list = [int(i.split("_")[1]) for i in block.keys() if "trial_" in i]
            trial_list = sorted(trial_list)
            for trial_num in trial_list:
                trial = block['trial_' + str(trial_num)]
                if trial == -1:

                    continue

                if prev_goal is None:
                    prev_goal = trial['goal_selected']
                    continue

                goal_value = trial['current_goal_value_before_outcome']
                goal_progress_pre = trial['goal_progress_pre']
                goal_selected = trial['goal_selected']
                action_selected = trial['action_selected']

                action_relevance = get_action_relevance_from_goal_progress(goal_selected, action_selected,
                                                                           goal_progress_pre)
                if action_relevance == 0:
                    prev_goal = None
                    continue
                current_goal_values.append(trial["stay_prob"])
                alt_goal_values.append(trial["switch_prob"])

                chosen_goal_progress = goal_progress_pre[goal_selected]
                chosen_goal_progress_pre = goal_progress_pre[prev_goal]

                progress_fraction = np.sum([chosen_goal_progress[key][0] for key in chosen_goal_progress.keys()]) / 6
                progress_fraction_pre = np.sum([chosen_goal_progress_pre[key][0] for key in chosen_goal_progress_pre.keys()]) / 6
                goal_values.append(goal_value)
                progress_fractions.append(progress_fraction)
                progress_fractions_pre.append(progress_fraction_pre)


                prev_goal = goal_selected
                print("**********")
                print("Trial: ", trial_num)
                print(prev_goal, goal_value, progress_fraction)

        corr1 = np.corrcoef(goal_values, progress_fractions)[0, 1]
        corr2 = np.corrcoef(current_goal_values, progress_fractions_pre)[0, 1]

        print(corr1, corr2)


        return corr1, corr2


if __name__ == "__main__":
    model_name = "momentum"
    model_verify = ModelVerify(model_name)
    subject_id = 12
    ACTIVE_SUBJECT_IDS = list(set(np.arange(10, 40)) - set(np.array([27])))
    ACTIVE_PREPROCESSED = list(set(ACTIVE_SUBJECT_IDS) - set(np.array([16, 22, 23, 31, 38, 39])))

    for subject_id in np.arange(12, 13):
        corrs= []
        for run in np.arange(1, 7):
            corr = model_verify.get_value_progress_correlation(subject_id, run)
            corrs.append(corr[0])

        print("Subject: ", subject_id, "Mean correlation: ", np.mean(corrs))


