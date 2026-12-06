
"""
plot transfer accuracy by training condition and rule type
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/clean_responses.csv'
OUT = ROOT / 'results/figures/transfer_accuracy.pdf'


def load_transfer():
    df = pd.read_csv(DATA)

    transfer = df[
        (df['phase'] == 'transfer') &
        (df['trial_kind'] == 'choice')
    ].copy()

    transfer['correct'] = pd.to_numeric(
        transfer['correct'], errors='raise'
    )

    return transfer


def plot_transfer(transfer):
    # Average trials within each participant first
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
        .reset_index()
    )

    summary['se'] = (
        summary['std'] / np.sqrt(summary['count'])
    )

    groups = ['AND', 'OR', 'MIX', 'CONTROL']
    rules = ['and', 'or', 'nested']

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(rules))
    width = 0.19

    for i, group in enumerate(groups):
        subset = (
            summary[summary['group'] == group]
            .set_index('rule_kind')
            .reindex(rules)
        )

        ax.bar(
            x + (i - 1.5) * width,
            subset['mean'] * 100,
            width,
            yerr=1.96 * subset['se'] * 100,
            capsize=2,
            label={
                'AND': 'AND-trained',
                'OR': 'OR-trained',
                'MIX': 'Mixed',
                'CONTROL': 'Control'
            }[group]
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

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches='tight')
    plt.show()

    print('\nSaved:', OUT)
    print('\nTransfer accuracy (%):')
    print(
        summary.pivot(
            index='group',
            columns='rule_kind',
            values='mean'
        ).mul(100).round(1)
    )


if __name__ == '__main__':
    transfer = load_transfer()
    plot_transfer(transfer)
