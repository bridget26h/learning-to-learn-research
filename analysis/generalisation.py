
"""
Human generalisation analysis

Compares generalisation accuracy across training groups and rule types
Accounts for repeated participant responses
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'clean_responses.csv'


def load_generalisation_data():
    df = pd.read_csv(DATA)

    # Keep yes/no trials from the transfer stage
    gen = df[
        (df['phase'] == 'transfer') &
        (df['trial_kind'] != 'choice') &
        (df['trial_kind'] != 'calibration')
    ].copy()

    print('Generalisation trial types:')
    print(gen['trial_kind'].value_counts())

    gen['correct'] = pd.to_numeric(
        gen['correct'], errors='raise'
    )

    print('\nParticipants:', gen['participant_id'].nunique())
    print('Generalisation responses:', len(gen))

    return gen


def generalisation_summary(gen):
    # Average accuracy for each participant and rule type
    participant = (
        gen.groupby(['participant_id', 'group', 'rule_kind'])['correct']
        .mean()
        .reset_index()
    )

    summary = (
        participant.groupby(['group', 'rule_kind'])['correct']
        .agg(['mean', 'std', 'count'])
        .round(3)
    )

    print('\nGeneralisation accuracy:')
    print(summary)

    return participant


def fit_generalisation_model(gen):
    # Group-by-rule-type interaction
    model = smf.gee(
        formula=(
            'correct ~ C(group, Treatment(reference="CONTROL")) '
            '* C(rule_kind, Treatment(reference="and"))'
        ),
        groups='participant_id',
        data=gen,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable()
    )

    result = model.fit()

    print('\nGEE results:')
    print(result.summary())

    # Joint test of the interaction terms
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


def response_bias_check(gen):
    # Compare yes/no responses with the correct answers
    print('\nCorrect answer distribution:')
    print(gen['correct_answer'].value_counts(dropna=False))

    print('\nParticipant responses:')
    print(gen['response'].value_counts(dropna=False))

    print('\nAccuracy by correct answer:')
    print(
        gen.groupby(['group', 'rule_kind', 'correct_answer'])
        ['correct']
        .mean()
        .round(3)
    )

def balanced_accuracy_summary(gen):
    # Accuracy for each answer class within each participant
    by_answer = (
        gen.groupby(
            ['participant_id', 'group',
             'rule_kind', 'correct_answer']
        )['correct']
        .mean()
        .unstack('correct_answer')
    )

    # Require both yes and no examples for a valid score
    by_answer['balanced_accuracy'] = (
        by_answer['yes'] + by_answer['no']
    ) / 2

    summary = (
        by_answer.reset_index()
        .groupby(['group', 'rule_kind'])['balanced_accuracy']
        .agg(['mean', 'std', 'count'])
        .round(3)
    )

    print('\nBalanced generalisation accuracy:')
    print(summary)

if __name__ == '__main__':
    gen = load_generalisation_data()
    generalisation_summary(gen)
    fit_generalisation_model(gen)
    response_bias_check(gen)
    balanced_accuracy_summary(gen)
