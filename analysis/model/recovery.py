"""
Script to see if our fitting can tell the four models apart when we know which one made the data

For each model (at the largest transfer weights), we make one fake participant per real participant.
The fake participant plays the real person's exact trials and answers by sampling from that model's
predictions, with mistakes (eps). Then we fit all four models to the fake answers exactly the way 
fit_models.py fits the real answers, and count which model wins.

If the model that made the data usually wins, the method can detect it. If the independent model
wins even on fake transfer data, the method can't tell the models apart with this design.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from fit_models import answer_probs, log_likelihoods, fit_each_person, compare_models

# the model that makes the fake data, and its (wOp, wDim)
GENERATING = {'independent': (0, 0), 'feature': (0, 3), 'operator': (3, 0), 'joint': (3, 3)}
EPS_FAKE = 0.2 # mistake rate for the fake participants (close to the real pooled fit)
N_REPEATS = 3 # fake datasets per generating model


def load_fits(sessions_file, fits_dir):
    """
    loads each participant's trials and the model's saved predictions for all 25 model settings
    """
    sessions = {s['participant_id']: s for s in json.load(open(sessions_file))}
    people = []
    for filename in sorted(os.listdir(fits_dir)):
        if not filename.endswith('.json'):
            continue
        fit = json.load(open(os.path.join(fits_dir, filename)))
        session = sessions[fit['participant_id']]
        people.append({'id': fit['participant_id'], 'group': session['group'],
                       'trials': [t for r in session['rules'] for t in r['trials']],
                       'results': fit['results']})
    return people


def fake_answers(trials, model_trials, eps, rng):
    """
    create fake answers to every trial by sampling from the model's prediction, with mistakes added (eps)
    """
    answers = []
    for trial, m in zip(trials, model_trials):
        if trial['kind'] == 'choice':
            p = np.array(m['p'])
            p = (1 - eps) * p + eps * (1 - p) / 3          # same mistake formula as fit_models.py
            answers.append(int(rng.choice(4, p=p / p.sum())))
        else:
            p_yes = (1 - eps) * m['pYes'] + eps * (1 - m['pYes'])
            answers.append('yes' if rng.random() < p_yes else 'no')
    return answers


def score(people, all_answers):
    """
    scores the fake answers for each fake participant for every model setting and returns the log-likelihoods
    """
    scored = []
    for person, answers in zip(people, all_answers):
        trials = [dict(t, response=a) for t, a in zip(person['trials'], answers)]
        settings = []
        for result in person['results']:
            p_answer, _, n_options = answer_probs(trials, result['trials'])
            settings.append({'wOp': result['wOp'], 'wDim': result['wDim'],
                             'loglik': log_likelihoods(p_answer, n_options)})
        scored.append({'id': person['id'], 'group': person['group'], 'trials': trials, 'settings': settings})
    return scored


def main(sessions_file, fits_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    people = load_fits(sessions_file, fits_dir)
    rng = np.random.default_rng(0)      # fixed seed, so reruns give the same fake data
    comparison_rows, weight_rows = [], []

    for true_model, (w_op, w_dim) in GENERATING.items():
        for repeat in range(N_REPEATS):
            all_answers = []
            for person in people:
                result = next(r for r in person['results'] if r['wOp'] == w_op and r['wDim'] == w_dim)
                all_answers.append(fake_answers(person['trials'], result['trials'], EPS_FAKE, rng))

            scored = score(people, all_answers)
            best = fit_each_person(scored)
            comparison = compare_models(scored, best)
            print(f'made by {true_model}, repeat {repeat + 1}: people best fit by',
                  dict(zip(comparison.model, comparison.n_people_best_fit)))

            for _, c in comparison.iterrows():
                comparison_rows.append({'true_model': true_model, 'repeat': repeat, 'fitted_model': c.model,
                                        'n_people_best_fit': c.n_people_best_fit,
                                        'per_person_delta_bic': c.per_person_delta_bic,
                                        'pooled_delta_bic': c.pooled_delta_bic,
                                        'pooled_wOp': c.pooled_wOp, 'pooled_wDim': c.pooled_wDim})
            joint = best[best.model == 'joint']
            for _, j in joint.iterrows():
                weight_rows.append({'true_model': true_model, 'repeat': repeat, 'participant_id': j.participant_id,
                                    'group': j.group, 'true_wOp': w_op, 'true_wDim': w_dim,
                                    'fitted_wOp': j.wOp, 'fitted_wDim': j.wDim, 'fitted_eps': j.eps})

    results = pd.DataFrame(comparison_rows)
    results.to_csv(os.path.join(out_dir, 'recovery_model_comparison.csv'), index=False)
    pd.DataFrame(weight_rows).to_csv(os.path.join(out_dir, 'recovery_joint_weights.csv'), index=False)

    print('\nAverage number of fake people (out of', len(people), ') best fit by each model (per-person BIC):')
    print(results.pivot_table(index='true_model', columns='fitted_model', values='n_people_best_fit')
          .reindex(index=list(GENERATING), columns=list(GENERATING)).round(1))
    print('\nPooled fit: average delta BIC vs. the best model (0 = winner):')
    print(results.pivot_table(index='true_model', columns='fitted_model', values='pooled_delta_bic')
          .reindex(index=list(GENERATING), columns=list(GENERATING)).round(1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
