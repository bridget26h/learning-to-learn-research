
"""
plot transfer accuracy by training condition and rule type
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from helpers import FIGURES, load_trials, participant_means

GROUPS = ['AND', 'OR', 'MIX', 'CONTROL']
GROUP_LABELS = {'AND': 'AND-trained', 'OR': 'OR-trained', 'MIX': 'Mixed', 'CONTROL': 'Control'}
RULES = ['and', 'or', 'nested']


def plot_transfer(transfer):
    summary = participant_means(transfer, ['group', 'rule_kind'])
   
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(RULES))
    width = 0.19

    for i, group in enumerate(GROUPS):
        subset = (
            summary[summary['group'] == group]
            .set_index('rule_kind')
            .reindex(RULES)
        )

        ax.bar(
            x + (i - 1.5) * width,
            subset['mean'] * 100,
            width,
            yerr=1.96 * subset['se'] * 100,
            capsize=2,
            label=GROUP_LABELS[group]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(['AND', 'OR', 'Nested'])
    ax.set_xlabel('Transfer rule type')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(0, 100)

    # Four-option multiple-choice chance level
    ax.axhline(
        25,
        linestyle='--',
        color='gray',
        linewidth=1,
        alpha=0.65
    )

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(length=0)

    ax.legend(
        frameon=False,
        ncol=2,
        fontsize=8,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.18)
    )

    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / 'transfer_accuracy.pdf'
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print('\nSaved:', path)

    print('\nTransfer accuracy (%):')
    print(summary.pivot(index='group', columns='rule_kind', values='mean').mul(100).round(1))
    

if __name__ == '__main__':
    plot_transfer(load_trials(['transfer'], 'choice'))
