"""
plot transfer learning and generalization accuracy by group and rule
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
    gen = load_trials(['transfer'], 'yesno')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    x = np.arange(len(RULES))
    width = .19
    for ax, data, title, chance in zip(axes, [transfer, gen],
            ['A. Transfer learning', 'B. Generalization'], [25, 50]):
        summary = participant_means(data, ['group', 'rule_kind'])
        for i, group in enumerate(GROUPS):
            s = summary[summary.group == group].set_index('rule_kind').reindex(RULES)
            ax.bar(x + (i - 1.5)*width, 100*s['mean'], width,
                   yerr=1.96*100*s.se, capsize=2, label=GROUP_LABELS[group])
        ax.set_xticks(x, ['AND', 'OR', 'Nested'])
        ax.set_xlabel('Transfer rule type')
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.axhline(chance, linestyle='--', color='gray', linewidth=1, alpha=.65)
        ax.spines[['top', 'right']].set_visible(False)
        print(title, '\n', summary.pivot(index='group', columns='rule_kind', values='mean').mul(100).round(1))
    axes[0].set_ylabel('Accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, .88])
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / 'transfer_accuracy.pdf'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', path)


if __name__ == '__main__':
    plot_transfer(load_trials(['transfer'], 'choice'))
