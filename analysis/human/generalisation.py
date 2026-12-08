
"""
Human generalisation analysis

Compares generalisation accuracy across training groups and rule types
Accounts for repeated participant responses
"""
from helpers import gee_interaction_test, load_trials, participant_means

def generalisation_summary(gen):
    summary = participant_means(gen, ['group', 'rule_kind'])
    print('\nGeneralisation accuracy (mean of participant means):')
    print(summary.round(3))
    return summary


def fit_generalisation_model(gen):
    return gee_interaction_test(
        gen,
        'correct ~ C(group, Treatment(reference="CONTROL")) * C(rule_kind, Treatment(reference="and"))',
        'Generalisation accuracy, group x rule type')


def response_bias_check(gen):
    # compare yes/no responses with the correct answers
    print('\nCorrect answer distribution:')
    print(gen['correct_answer'].value_counts(dropna=False))
    print('\nParticipant responses:')
    print(gen['response'].value_counts(dropna=False))
    print('\nAccuracy by correct answer:')
    print(gen.groupby(['group', 'rule_kind', 'correct_answer'])['correct'].mean().round(3))


def balanced_accuracy_summary(gen):
    # accuracy on "yes" items and on "no" items, within each participant and rule type
    by_answer = (
        gen.groupby(['participant_id', 'group', 'rule_kind', 'correct_answer'])['correct']
        .mean()
        .unstack('correct_answer')
    )
    # balanced accuracy = average of the two; missing if a participant had no "yes" (or no "no") items
    by_answer['balanced_accuracy'] = (by_answer['yes'] + by_answer['no']) / 2
    summary = (
        by_answer.reset_index()
        .groupby(['group', 'rule_kind'])['balanced_accuracy']
        .agg(['mean', 'std', 'count'])
        .round(3)
    )
    print('\nBalanced generalisation accuracy:')
    print(summary)
    return summary


if __name__ == '__main__':
    gen = load_trials(['transfer'], 'yesno')
    print('Participants:', gen['participant_id'].nunique(), '| generalisation responses:', len(gen))
    generalisation_summary(gen)
    fit_generalisation_model(gen)
    response_bias_check(gen)
    balanced_accuracy_summary(gen)
