
"""
compare model predictions with participant responses

compute negative log likelihood (NLL) for each
participant and transfer-weight configuration
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / 'data/processed/sessions.json'
FITS = ROOT / 'results/fits'
OUTPUT = ROOT / 'results/tables/model_nll.csv'

EPS = 1e-12

def load_sessions():
    with open(SESSIONS) as f:
        sessions = json.load(f)

    return {
        s['participant_id']: s
        for s in sessions
    }


def observed_responses(session):
    trials = {}

    for rule in session['rules']:
        for trial in rule['trials']:
            trials[trial['trial_number']] = trial

    return trials


def trial_nll(prediction, observation, epsilon=0.0):
    if prediction['kind'] != observation['kind']:
        raise ValueError('Trial types do not match')

    if prediction['kind'] == 'choice':
        response = observation['response']
        probabilities = prediction['p']

        p_model = probabilities[response]
        p = (1 - epsilon) * p_model + epsilon / 4

    elif prediction['kind'] == 'yesno':
        response = observation['response']
        p_yes = np.clip(prediction['pYes'], 0.0, 1.0)

        if response == 'yes':
            p_model = p_yes
        elif response == 'no':
            p_model = 1 - p_yes
        else:
            raise ValueError(f'Unknown response: {response}')

        p = (1 - epsilon) * p_model + epsilon / 2

    else:
        raise ValueError('Unknown trial type')

    p = np.clip(p, EPS, 1.0)

    return -np.log(p)


def model_family(w_op, w_dim):
    if w_op == 0 and w_dim == 0:
        return 'independent'
    if w_op == 0:
        return 'feature'
    if w_dim == 0:
        return 'operator'
    return 'joint'


def trial_phase_map(session):
    phases = {}

    for rule in session['rules']:
        for trial in rule['trials']:
            phases[trial['trial_number']] = rule['phase']

    return phases



def compare_models():
    sessions = load_sessions()
    rows = []

    files = sorted(FITS.glob('*.json'))
    print('Fit files:', len(files))

    for file in files:
        with open(file) as f:
            fit = json.load(f)

        pid = fit['participant_id']

        if pid not in sessions:
            continue

        observations = observed_responses(sessions[pid])
        phases = trial_phase_map(sessions[pid])

        for setting in fit['results']:
            nll_by_phase = {
                'single': 0.0,
                'operator': 0.0,
                'transfer_choice': 0.0,
                'generalisation': 0.0
            }

            for prediction in setting['trials']:
                trial_number = prediction['trial_number']
                observation = observations[trial_number]

                loss = trial_nll(prediction, observation, epsilon=0.10)
                phase = phases[trial_number]

                if phase == 'transfer':
                    if prediction['kind'] == 'yesno':
                        key = 'generalisation'
                    else:
                        key = 'transfer_choice'
                else:
                    key = phase

                nll_by_phase[key] += loss

            rows.append({
                'participant_id': pid,
                'group': sessions[pid]['group'],
                'wOp': setting['wOp'],
                'wDim': setting['wDim'],
                'family': model_family(
                    setting['wOp'], setting['wDim']
                ),
                'nll': sum(nll_by_phase.values()),
                **nll_by_phase
            })

    results = pd.DataFrame(rows)

    # Check that we have exactly 25 configurations per participant
    assert len(results) == 25 * results['participant_id'].nunique()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)

    print('\nParticipants evaluated:',
          results['participant_id'].nunique())

    print('\nMean NLL by model family and weight setting:')
    summary = (
        results.groupby(['family', 'wOp', 'wDim'])['nll']
        .agg(['mean', 'std', 'count'])
        .round(2)
    )
    print(summary)

    print('\nMean NLL by phase (best weights per family):')

    phase_cols = [
        'single',
        'operator',
        'transfer_choice',
        'generalisation'
    ]

    means = (
        results.groupby(['family', 'wOp', 'wDim'])[phase_cols]
        .mean()
    )

    best = (
        results.groupby(['family', 'wOp', 'wDim'])['nll']
        .mean()
        .groupby(level='family')
        .idxmin()
    )

    for family, index in best.items():
        print(f'\n{family}: wOp={index[1]}, wDim={index[2]}')
        print(means.loc[index].round(2))

    print('\nSaved:', OUTPUT)


def diagnose_generalisation():
    sessions = load_sessions()

    total = 0
    extreme = 0
    large_loss = 0
    losses = []

    for file in FITS.glob('*.json'):
        with open(file) as f:
            fit = json.load(f)

        pid = fit['participant_id']
        observations = observed_responses(sessions[pid])

        # Diagnose the independent model only
        baseline = next(
            setting for setting in fit['results']
            if setting['wOp'] == 0
            and setting['wDim'] == 0
        )

        for prediction in baseline['trials']:
            if prediction['kind'] != 'yesno':
                continue

            trial_number = prediction['trial_number']
            observation = observations[trial_number]

            p_yes = prediction['pYes']
            loss = trial_nll(prediction, observation)

            total += 1
            losses.append(loss)

            if p_yes < 0.001 or p_yes > 0.999:
                extreme += 1

            if loss > 10:
                large_loss += 1

    print('\nGeneralisation probability diagnostic:')
    print('Total yes/no predictions:', total)
    print('Extreme probabilities:', extreme)
    print('Trials with NLL > 10:', large_loss)
    print('Median trial NLL:', round(np.median(losses), 3))
    print('Mean trial NLL:', round(np.mean(losses), 3))
    print('Maximum trial NLL:', round(np.max(losses), 3))



def noise_sensitivity():
    sessions = load_sessions()
    epsilons = [0.0, 0.05, 0.1, 0.2]

    totals = {eps: [] for eps in epsilons}

    for file in FITS.glob('*.json'):
        with open(file) as f:
            fit = json.load(f)

        pid = fit['participant_id']
        observations = observed_responses(sessions[pid])

        baseline = next(
            setting for setting in fit['results']
            if setting['wOp'] == 0
            and setting['wDim'] == 0
        )

        for eps in epsilons:
            loss = 0.0

            for prediction in baseline['trials']:
                observation = observations[
                    prediction['trial_number']
                ]

                loss += trial_nll(
                    prediction, observation, epsilon=eps
                )

            totals[eps].append(loss)

    print('\nResponse-noise sensitivity (independent model):')

    for eps in epsilons:
        print(
            f'epsilon={eps:.2f}: '
            f'mean NLL={np.mean(totals[eps]):.2f}'
        )



def compare_by_group():
    results = pd.read_csv(OUTPUT)

    # Use the best overall weight setting in each family
    best_weights = {
        'independent': (0, 0),
        'feature': (0, 0.1),
        'operator': (0.1, 0),
        'joint': (0.1, 0.1)
    }

    selected = []

    for family, (w_op, w_dim) in best_weights.items():
        subset = results[
            (results['family'] == family) &
            (np.isclose(results['wOp'], w_op)) &
            (np.isclose(results['wDim'], w_dim))
        ]
        selected.append(subset)

    selected = pd.concat(selected)

    summary = (
        selected.groupby(['group', 'family'])[
            ['transfer_choice', 'generalisation']
        ]
        .mean()
        .round(2)
    )

    print('\nModel NLL by training group:')
    print(summary)


def paired_model_comparison():
    results = pd.read_csv(OUTPUT)

    weights = {
        'independent': (0, 0),
        'feature': (0, 0.1),
        'operator': (0.1, 0),
        'joint': (0.1, 0.1)
    }

    selected = []

    for family, (w_op, w_dim) in weights.items():
        subset = results[
            (results['family'] == family) &
            (np.isclose(results['wOp'], w_op)) &
            (np.isclose(results['wDim'], w_dim))
        ]
        selected.append(subset)

    selected = pd.concat(selected)

    wide = selected.pivot(
        index='participant_id',
        columns='family',
        values='transfer_choice'
    )

    print('\nPaired transfer NLL comparisons:')

    for family in ['feature', 'operator', 'joint']:
        difference = wide[family] - wide['independent']
        test = stats.ttest_rel(
            wide[family],
            wide['independent']
        )

        print(
            f'{family}: mean delta NLL={difference.mean():.3f}, '
            f't={test.statistic:.3f}, p={test.pvalue:.4f}'
        )


if __name__ == '__main__':
    compare_models()
    diagnose_generalisation()
    noise_sensitivity()
    compare_by_group()
    paired_model_comparison()
