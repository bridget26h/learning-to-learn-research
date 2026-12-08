
"""
Human transfer analysis

Compares accuracy across training groups and transfer rule types.
Uses a binomial GEE to account for repeated responses
from the same participant.
"""

from helpers import gee_interaction_test, load_trials, participant_means


def transfer_summary(transfer):
    summary = participant_means(transfer, ['group', 'rule_kind'])

    print('\nTransfer accuracy:')
    print(summary)

    return summary


def fit_transfer_model(transfer):
    # Main group-by-rule-type interaction
    return gee_interaction_test(
            transfer,
            'correct ~ C(group, Treatment(reference="CONTROL")) * C(rule_kind, Treatment(reference="and"))',
            'Transfer accuracy, group x rule type')

def fit_learning_speed(transfer):
    """
    test if learning across OR transfer trials
    differs between training groups
    """
    or_data = transfer[transfer['rule_kind'] == 'or']
    return gee_interaction_test(
        or_data,
        'correct ~ C(group, Treatment(reference="CONTROL")) * C(trial_position, Treatment(reference=1))',
        'OR transfer learning speed, group x trial position')



if __name__ == '__main__':
    transfer = load_trials(['transfer'], 'choice')
    print('Participants:', transfer['participant_id'].nunique(), '| transfer responses:', len(transfer))
    transfer_summary(transfer)
    fit_transfer_model(transfer)
    fit_learning_speed(transfer)
