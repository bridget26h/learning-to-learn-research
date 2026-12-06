
"""
Human transfer analysis

Compares accuracy across training groups and transfer rule types.
Uses a binomial GEE to account for repeated responses
from the same participant.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'clean_responses.csv'

def load_transfer_data():
    df = pd.read_csv(DATA)

    # Keep participants with all 108 unique trials
    counts = df.groupby('participant_id')['trial_number'].nunique()
    complete_ids = counts[counts == 108].index

    df = df[df['participant_id'].isin(complete_ids)].copy()

    # Only multiple-choice transfer trials
    transfer = df[
        (df['phase'] == 'transfer') &
        (df['trial_kind'] == 'choice')
    ].copy()

    transfer['correct'] = pd.to_numeric(
        transfer['correct'], errors='raise'
    )

    transfer['trial_position'] = transfer['trial_in_rule'] + 1

    print('Complete participants:', len(complete_ids))
    print('Transfer responses:', len(transfer))

    return transfer


def transfer_summary(transfer):
    # One accuracy value per participant and rule type
    participant = (
        transfer.groupby(
            ['participant_id', 'group', 'rule_kind']
        )['correct']
        .mean()
        .reset_index()
    )

    summary = (
        participant.groupby(['group', 'rule_kind'])['correct']
        .agg(['mean', 'std', 'count'])
        .round(3)
    )

    print('\nTransfer accuracy:')
    print(summary)

    return participant


def fit_transfer_model(transfer):
    # Main group-by-rule-type interaction
    model = smf.gee(
        formula=(
            'correct ~ C(group, Treatment(reference="CONTROL")) '
            '* C(rule_kind, Treatment(reference="and"))'
        ),
        groups='participant_id',
        data=transfer,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable()
    )

    result = model.fit()

    print('\nGEE results:')
    print(result.summary())

    # Omnibus interaction test
    terms = [
        name for name in result.params.index
        if ':' in name
    ]

    R = np.zeros((len(terms), len(result.params)))

    for i, term in enumerate(terms):
        R[i, result.params.index.get_loc(term)] = 1

    test = result.wald_test(R)

    print('\nGroup x rule type interaction:')
    print(test)

    return result

def fit_learning_speed(transfer):
    """
    test if learning across OR transfer trials
    differs between training groups
    """
    or_data = transfer[
        transfer['rule_kind'] == 'or'
    ].copy()

    or_data['trial_position'] = (
        or_data['trial_in_rule'] + 1
    )

    # treat trial position as categorical variable
    # to allow nonlinear learning curves
    model = smf.gee(
        formula=(
            'correct ~ C(group, Treatment(reference="CONTROL")) '
            '* C(trial_position, Treatment(reference=1))'
        ),
        groups='participant_id',
        data=or_data,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable()
    )

    result = model.fit()

    print('\nOR transfer learning-speed analysis:')
    print(result.summary())

    # jointly test whether learning curves differ by group
    terms = [
        name for name in result.params.index
        if ':' in name
    ]

    R = np.zeros((len(terms), len(result.params)))

    for i, term in enumerate(terms):
        R[i, result.params.index.get_loc(term)] = 1

    test = result.wald_test(R)

    print('\nGroup x trial position interaction:')
    print(test)

    return result


if __name__ == '__main__':
    transfer = load_transfer_data()
    transfer_summary(transfer)
    fit_transfer_model(transfer)
    fit_learning_speed(transfer)
