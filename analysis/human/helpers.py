"""
code modules for the human behaviour analyses 
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]  
DATA = ROOT / 'data/processed/clean_responses.csv'
FIGURES = ROOT / 'results/figures'


def load_trials(phases, kind):
    """
    cleaned responses for the given phases and trial kind ('choice' or 'yesno'),
    with 'correct' as a number and trial_position counted from 1
    """
    df = pd.read_csv(DATA)
    trials = df[df['phase'].isin(phases) & (df['trial_kind'] == kind)].copy()
    trials['correct'] = pd.to_numeric(trials['correct'], errors='raise')
    trials['trial_position'] = trials['trial_in_rule'] + 1
    return trials


def participant_means(trials, by):
    """
    accuracy averaged within each participant first, then summarised by group,
    so people with more trials don't count more
    """
    participant = trials.groupby(['participant_id'] + by)['correct'].mean().reset_index()
    summary = participant.groupby(by)['correct'].agg(['mean', 'std', 'count']).reset_index()
    summary['se'] = summary['std'] / np.sqrt(summary['count'])
    return summary


def gee_interaction_test(data, formula, label):
    """
    binomial GEE: logistic regression where answers from the same participant are allowed to be
    correlated (exchangeable correlation, clustered by participant). Then a joint Wald test of all
    the interaction terms (the ':' terms): do the effects differ by group?
    """
    model = smf.gee(formula=formula, groups='participant_id', data=data,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    result = model.fit()
    print(f'\n{label}: GEE results')
    print(result.summary())

    terms = [name for name in result.params.index if ':' in name]
    R = np.zeros((len(terms), len(result.params)))     # one row per interaction term
    for i, term in enumerate(terms):
        R[i, result.params.index.get_loc(term)] = 1
    test = result.wald_test(R, scalar=True)
    print(f'\n{label}: joint test of the interaction terms')
    print(test)
    return result, test
