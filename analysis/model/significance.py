"""
Significance tests for the model comparison to see if the transfer models' gains in fit are significant
1. Likelihood-ratio test: 2 x (gain in log-likelihood) compared with a chi-square distribution,
   df = number of extra parameters. 
2. Parametric bootstrap
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2

from fit_models import MODELS, compare_models, fit_each_person
from recovery import fake_answers, load_fits, score

TRANSFER_MODELS = ['feature', 'operator', 'joint']


def pooled_gains(comparison):
    """
    each transfer model's pooled log-likelihood minus the independent model's
    """
    ll = comparison.set_index('model')['pooled_loglik']
    return {model: ll[model] - ll['independent'] for model in TRANSFER_MODELS}


def likelihood_ratio_tests(real_gain):
    """
    2 x gain vs. a chi-square with df = extra parameters
    """
    rows = {}
    for model in TRANSFER_MODELS:
        df = MODELS[model]['k'] - MODELS['independent']['k']
        stat = 2 * real_gain[model]
        rows[model] = {'lrt_stat': stat, 'lrt_df': df, 'lrt_p': chi2.sf(stat, df)}
    return rows


def bootstrap_gains(people, eps_by_person, n_fake, rng):
    """
    pooled gains of each transfer model on n_fake datasets made by the independent model
    """
    gains = {model: [] for model in TRANSFER_MODELS}
    for k in range(n_fake):
        all_answers = []
        for person in people:
            result = next(r for r in person['results'] if r['wOp'] == 0 and r['wDim'] == 0)
            all_answers.append(fake_answers(person['trials'], result['trials'], eps_by_person[person['id']], rng))
        scored = score(people, all_answers)
        fake_gain = pooled_gains(compare_models(scored, fit_each_person(scored)))
        for model in TRANSFER_MODELS:
            gains[model].append(fake_gain[model])
        if (k + 1) % 20 == 0:
            print(f'  {k + 1}/{n_fake} fake datasets')
    return {model: np.array(g) for model, g in gains.items()}


def main(sessions_file, fits_dir, tables_dir, n_fake):
    comparison = pd.read_csv(os.path.join(tables_dir, 'model_comparison.csv'))
    best = pd.read_csv(os.path.join(tables_dir, 'best_params_per_participant.csv'))
    real_gain = pooled_gains(comparison)
    lrt = likelihood_ratio_tests(real_gain)

    # each real person's fitted eps under the independent model, used for their fake twin
    independent = best[best.model == 'independent']
    eps_by_person = dict(zip(independent.participant_id, independent.eps))

    people = load_fits(sessions_file, fits_dir)
    rng = np.random.default_rng(1)      # fixed seed, so reruns give the same fake data
    print(f'making {n_fake} fake datasets from the independent model...')
    fake = bootstrap_gains(people, eps_by_person, n_fake, rng)

    rows = []
    for model in TRANSFER_MODELS:
        g = fake[model]
        rows.append({'model': model, 'real_gain_loglik': real_gain[model], **lrt[model],
                     'bootstrap_p': (1 + (g >= real_gain[model] - 1e-9).sum()) / (1 + len(g)),
                     'n_fake': len(g), 'fake_gain_mean': g.mean(), 'fake_gain_95th': np.percentile(g, 95)})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(tables_dir, 'significance.csv'), index=False)
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sessions')
    parser.add_argument('fits_dir')
    parser.add_argument('tables_dir')
    parser.add_argument('--n-fake', type=int, default=200)
    args = parser.parse_args()
    main(args.sessions, args.fits_dir, args.tables_dir, args.n_fake)
