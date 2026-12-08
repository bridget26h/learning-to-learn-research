"""
Fits the four models to the human data and compares them

Uses models' saved predictions for every participant's trials for every (wOp, wDim) setting
Here, we add mistakes (epsilon) and find the parameters that make each person's actual answers most likely

To account for human error: 1 - eps the person answers as the model would and
chance eps they make a mistake and pick one of the other answers
"""
import json
import os
import sys

import numpy as np
import pandas as pd

EPS_VALUES = np.linspace(0.001, 0.75, 150) # 0.75 = answering at random

# model definitions
# k = number of free parameters 
MODELS = {
    'independent': {'k': 1, 'uses': lambda w_op, w_dim: w_op == 0 and w_dim == 0},
    'feature':     {'k': 2, 'uses': lambda w_op, w_dim: w_op == 0},
    'operator':    {'k': 2, 'uses': lambda w_op, w_dim: w_dim == 0},
    'joint':       {'k': 3, 'uses': lambda w_op, w_dim: True},
}



def answer_probs(trials, model_trials):
    """
    model's chance of each human answer and of the correct answer
    """
    p_human, p_correct, n_options = [], [], []
    # loops through each trial + corresponding model prediction
    for trial, m in zip(trials, model_trials):
        if trial['kind'] == 'choice':
            p_human.append(m['p'][trial['response']]) # how likely was the human's answer
            p_correct.append(m['p'][trial['correct_index']]) # how likely was correct answer
            n_options.append(4)
        else: # same but for yes/no trials
            p_yes = m['pYes']
            p_human.append(p_yes if trial['response'] == 'yes' else 1 - p_yes)
            p_correct.append(p_yes if trial['correct_answer'] == 'yes' else 1 - p_yes)
            n_options.append(2)
    return np.array(p_human), np.array(p_correct), np.array(n_options)


def add_mistakes(p, n_options, eps):
    """
    P(answer) = (1 - eps) * p + eps * (1 - p) / (number of other answers)
    """
    return (1 - eps) * p + eps * (1 - p) / (n_options - 1)


def log_likelihoods(p_human, n_options):
    """
    log-likelihood of all of a person's answers, for every eps value
    """
    return np.array([np.log(add_mistakes(p_human, n_options, eps)).sum() for eps in EPS_VALUES])



def load_people(sessions_file, fits_dir):
    """
    returns one entry per participant including their trials and, for each setting, the log-likelihood per eps
    """
    sessions = {s['participant_id']: s for s in json.load(open(sessions_file))} # saves sessions by person
    people = []
    # loops through each participant's fit file
    for filename in sorted(os.listdir(fits_dir)):
        if not filename.endswith('.json'):
            continue
        fit = json.load(open(os.path.join(fits_dir, filename)))
        session = sessions[fit['participant_id']]
        trials = [dict(t, phase=r['phase'], rule_kind=r['rule_kind'], familiarity=r['feature_familiarity'])
                  for r in session['rules'] for t in r['trials']]
        settings = []
        for result in fit['results']:
            p_human, p_correct, n_options = answer_probs(trials, result['trials']) # model's predictions
            settings.append({'wOp': result['wOp'], 'wDim': result['wDim'], 'p_correct': p_correct,
                             'n_options': n_options, 'loglik': log_likelihoods(p_human, n_options)})
        people.append({'id': fit['participant_id'], 'group': session['group'], 'trials': trials,
                       'settings': settings}) # used downstream to find best parameters and compare models
    return people


def fit_each_person(people):
    """
    finds each person's best parameters for each model (one row per person per model)
    returns a table with 4 rows per person with best params + log-likelihood + BIC for each model
    """
    rows = []
    for person in people:
        n_trials = len(person['trials'])
        for model, info in MODELS.items():
            best = None
            for s in person['settings']:
                if not info['uses'](s['wOp'], s['wDim']): # skip settings that aren't part of model
                    continue
                i = int(np.argmax(s['loglik'])) # gets best eps for this model setting
                if best is None or s['loglik'][i] > best['loglik']:
                    best = {'participant_id': person['id'], 'group': person['group'], 'model': model,
                            'wOp': s['wOp'], 'wDim': s['wDim'], 'eps': EPS_VALUES[i], 'loglik': s['loglik'][i],
                            'bic': info['k'] * np.log(n_trials) - 2 * s['loglik'][i]} # computes BIC (lower is better)
            rows.append(best)
    return pd.DataFrame(rows) 


def compare_models(people, best):
    """
    takes in list of people (from load_people) and table of best parameters per person (from fit_each_person)
    compares models in 2 ways
    - per person - finds each person's lowest-BIC model and counts how many people were best fit by each model
    - pooled - sums log-likelihoods across all people for each model and finds the best
    returns a table with one row per model with both comparisons
    """
    winners = best.loc[best.groupby('participant_id')['bic'].idxmin(), 'model'].value_counts() # counts how many people were best fit by each model
    n_all = sum(len(p['trials']) for p in people) # total number of trials across all participants
    rows = []
    # loops over the 4 models
    for model, info in MODELS.items():
        b = best[best.model == model] # keeps only this model's rows from best
        pooled_ll, pooled = -np.inf, None # best log-likelihood, will hold winning parameters
        # loops through 25 settings (position j, setting itself s)
        for j, s in enumerate(people[0]['settings']):
            if not info['uses'](s['wOp'], s['wDim']): # skips settings that aren't part of model
                continue
            total = sum(p['settings'][j]['loglik'] for p in people) # summed over people, per eps
            i = int(np.argmax(total)) # idx of best eps for this setting
            if total[i] > pooled_ll:
                pooled_ll, pooled = total[i], (s['wOp'], s['wDim'], EPS_VALUES[i])
        rows.append({
            'model': model, 'free_params': info['k'],
            'per_person_total_loglik': b.loglik.sum(), 'per_person_total_bic': b.bic.sum(),
            'n_people_best_fit': int(winners.get(model, 0)),
            'pooled_loglik': pooled_ll, 'pooled_bic': info['k'] * np.log(n_all) - 2 * pooled_ll,
            'pooled_wOp': pooled[0], 'pooled_wDim': pooled[1], 'pooled_eps': pooled[2]})
    comparison = pd.DataFrame(rows)
    comparison['per_person_delta_bic'] = comparison.per_person_total_bic - comparison.per_person_total_bic.min()
    comparison['pooled_delta_bic'] = comparison.pooled_bic - comparison.pooled_bic.min()
    return comparison


def trial_predictions(people, best):
    """
    for each trial, returns whether the person was correct, and each model's P(correct) at that person's best fit
    for plots
    """
    rows = []
    for person in people:
        preds = {}
        #loops over 4 models
        for model in MODELS:
            b = best[(best.participant_id == person['id']) & (best.model == model)].iloc[0] # best params for this person and this model
            s = next(s for s in person['settings'] if s['wOp'] == b.wOp and s['wDim'] == b.wDim)
            preds[model] = add_mistakes(s['p_correct'], s['n_options'], b.eps) # add eps effect on P(correct)
        # loops over each trial for this person
        for n, trial in enumerate(person['trials']):
            row = {'participant_id': person['id'], 'group': person['group'], 'phase': trial['phase'], # info about trial
                   'rule_kind': trial['rule_kind'], 'familiarity': trial['familiarity'],
                   'kind': trial['kind'], 'trial_in_rule': trial['trial_in_rule'], 'humans': trial['correct']}
            row.update({model: preds[model][n] for model in MODELS}) # adds 4 model preds for this trial that the person gets it right
            rows.append(row)
    return pd.DataFrame(rows)


def main(sessions_file, fits_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    people = load_people(sessions_file, fits_dir)
    print(f'{len(people)} participants')

    best = fit_each_person(people)
    best.to_csv(os.path.join(out_dir, 'best_params_per_participant.csv'), index=False)

    comparison = compare_models(people, best)
    comparison.to_csv(os.path.join(out_dir, 'model_comparison.csv'), index=False)
    print(comparison.to_string(index=False))

    trial_predictions(people, best).to_csv(os.path.join(out_dir, 'trial_predictions.csv'), index=False)
    print(f'tables written to {out_dir}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
