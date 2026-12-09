"""
Makes the figures from the tables that fit_models.py wrote.

- fig_learning_curves.png: choice accuracy across the 6 trials of a rule, humans vs. models
- fig_transfer_first_trials.png: first two trials of each transfer rule, by group
- fig_joint_weights.png: the joint model's best (wOp, wDim) per person, by group
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ['independent', 'feature', 'operator', 'joint']
GROUPS = ['AND', 'OR', 'MIX', 'CONTROL']
COLORS = {'humans': '#3d3d3a', 'independent': '#257de0', 'feature': '#f47230',
          'operator': '#00b894', 'joint': '#f2a600'}
MARKERS = {'humans': 's', 'independent': 'o', 'feature': '^', 'operator': 'D', 'joint': 'v'}


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e5e5e5')
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.02)


def plot_learning_curves(pred, out_dir):
    """
    shows accuracy across the 6 trials of a rule
    humans vs models, for each phase and rule kind
    """
    choice = pred[pred.kind == 'choice']
    panels = [('single', 'single'), ('operator', 'and'), ('operator', 'or'),
                ('transfer', 'and'), ('transfer', 'or'), ('transfer', 'nested')]
    titles = ['A. Single-feature stage', 'B. AND training', 'C. OR training',
                'D. AND transfer', 'E. OR transfer', 'F. Nested transfer']
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.1), sharey=True, sharex=True)
    axes = axes.ravel()
    for i, (ax, (phase, kind)) in enumerate(zip(axes, panels)):
        d = choice[(choice.phase == phase) & (choice.rule_kind == kind)]
        for who in ['humans'] + MODELS:
            curve = d.groupby('trial_in_rule')[who].mean()
            ax.plot(curve.index + 1, curve.values, color=COLORS[who], marker=MARKERS[who],
                    linewidth=2 if who == 'humans' else 1.5, label=who)
        ax.set_title(titles[i], fontsize=10)
        ax.set_xticks(range(1, 7))
        if i >= 3:
            ax.set_xlabel('Trial within rule')
        ax.axhline(.25, color='gray', linestyle=':', linewidth=.8)
        tidy(ax)
    axes[0].set_ylabel('P(correct)')
    axes[3].set_ylabel('P(correct)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False)
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.savefig(os.path.join(out_dir, 'fig_learning_curves_compact.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_transfer(pred, out_dir):
    """
    shows the second trial of each transfer rule by group
    """
    d = pred[(pred.phase == 'transfer') & (pred.kind == 'choice') & (pred.trial_in_rule == 1)]
    panels = [('and', 'familiar'), ('and', 'new'), ('or', 'familiar'), ('or', 'new')]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (kind, fam) in zip(axes, panels):
        p = d[(d.rule_kind == kind) & (d.familiarity == fam)].groupby('group').mean(numeric_only=True).reindex(GROUPS)
        x = np.arange(len(GROUPS))
        ax.bar(x, p['humans'], width=0.6, color='#d9d9d6', edgecolor='white', linewidth=2, label='humans')
        for k, model in enumerate(MODELS):
            ax.plot(x + (k - 1.5) * 0.12, p[model], linestyle='none', marker=MARKERS[model], markersize=8,
                    color=COLORS[model], markeredgecolor='white', label=model)
        ax.set_xticks(x, GROUPS)
        ax.set_title(f'{kind.upper()} transfer, {fam} features')
        tidy(ax)
    axes[0].set_ylabel('P(correct), trial 2')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False)
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.savefig(os.path.join(out_dir, 'fig_transfer_first_trials.png'), dpi=200)
    plt.close(fig)


def plot_joint_weights(joint, out_dir):
    """
    shows the weights of the joint model. how many people got each (wOp, wDim) combination by group
    """
    values = sorted(set(joint.wOp) | set(joint.wDim))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, g in zip(axes, GROUPS):
        d = joint[joint.group == g]
        for (w_op, w_dim), n in d.groupby(['wOp', 'wDim']).size().items():
            x, y = values.index(w_dim), values.index(w_op)
            ax.scatter(x, y, s=40 + 60 * n, color='#257de0', edgecolor='white', linewidth=2)
            ax.annotate(str(n), (x, y), ha='center', va='center', fontsize=7, color='white')
        ax.set_xticks(range(len(values)), values)
        ax.set_yticks(range(len(values)), values)
        ax.set_xlabel('wDim (feature transfer)')
        ax.set_title(f'{g} group (n={len(d)})')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('wOp (operator transfer)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_joint_weights.png'), dpi=200)
    plt.close(fig)


def table_operator_weights(best, recovery, out_dir):
    """
    share of people whose best joint-model fit has wOp at the top of the grid (3), by group.
    compares the real data with recovery.py's fake data, where we know the true weights, to show
    what share we'd expect from noise alone
    """
    top = best.wOp.max()
    joint = best[best.model == 'joint']
    rows = []
    for g in GROUPS:
        d = joint[joint.group == g]
        row = {'group': g, 'n_people': len(d),
               'real_n_at_top': int((d.wOp == top).sum()),
               'real_share_at_top': round((d.wOp == top).mean(), 2)}
        for true_model in MODELS:   # fake data made by each model (only those recovery.py ran)
            f = recovery[(recovery.group == g) & (recovery.true_model == true_model)]
            if len(f) > 0:
                row[f'fake_{true_model}_share_at_top'] = round((f.fitted_wOp == top).mean(), 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, 'table_operator_weights.csv'), index=False)
    print(table.to_string(index=False))


def main(tables_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pred = pd.read_csv(os.path.join(tables_dir, 'trial_predictions.csv'))
    best = pd.read_csv(os.path.join(tables_dir, 'best_params_per_participant.csv'))
    plot_learning_curves(pred, out_dir)
    plot_transfer(pred, out_dir)
    plot_joint_weights(best[best.model == 'joint'], out_dir)
    print(f'figures written to {out_dir}')
    recovery_file = os.path.join(tables_dir, 'recovery_joint_weights.csv')
    if os.path.exists(recovery_file):
        table_operator_weights(best, pd.read_csv(recovery_file), tables_dir)
    else:
        print('no recovery_joint_weights.csv yet: run analysis/recovery.py first to make the weights table')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
