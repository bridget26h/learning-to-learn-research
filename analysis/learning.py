
"""
Learning performance analysis

Compare accuracy across six learning trials for single-feature, AND, and OR rules.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/clean_responses.csv'
FIGURES = ROOT / 'results/figures'


def load_learning_data():
    df = pd.read_csv(DATA)

    learning = df[
        (df['phase'].isin(['single', 'operator'])) &
        (df['trial_kind'] == 'choice')
    ].copy()

    learning['correct'] = pd.to_numeric(
        learning['correct'], errors='raise'
    )

    learning['trial_position'] = (
        learning['trial_in_rule'] + 1
    )

    return learning


def learning_summary(learning):
    summary = (
        learning.groupby(['rule_kind', 'trial_position'])['correct']
        .agg(['mean', 'count'])
        .reset_index()
    )

    print('\nLearning accuracy by rule type:')
    print(summary.round(3))

    return summary


def plot_learning_curves(summary):
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))

    labels = {
        'and': 'AND',
        'or': 'OR',
        'single': 'Single-feature'
    }

    for rule in ['and', 'or', 'single']:
        data = summary[summary['rule_kind'] == rule]

        ax.plot(
            data['trial_position'],
            data['mean'] * 100,
            marker='o',
            markersize=4,
            linewidth=2,
            label=labels[rule]
        )

    ax.set_xlabel('Trial within rule')
    ax.set_ylabel('Accuracy (%)')

    ax.set_xticks(range(1, 7))
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 103)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.grid(axis='y', alpha=0.15)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc='lower right')

    plt.tight_layout()

    path = FIGURES / 'learning_curves.pdf'
    fig.savefig(path, bbox_inches='tight')
    plt.show()

    print('\nSaved figure:', path)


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

    # Treat trial position as a categorical variable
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

    # Jointly test whether learning curves differ by group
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
    learning = load_learning_data()
    summary = learning_summary(learning)
    plot_learning_curves(summary)
