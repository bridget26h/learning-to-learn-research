"""
Compare familiar vs held-out feature dimensions during transfer phase
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from helpers import ROOT, FIGURES, load_trials, participant_means


def analyse_familiarity(trials):
    # nested rules always contain the held-out dimension -> exclude
    d = trials[trials.rule_kind.isin(['and', 'or']) &
               trials.feature_familiarity.isin(['familiar', 'new'])].copy()
    formula = ('correct ~ C(group) * C(rule_kind) + '
               'C(feature_familiarity) * C(rule_kind)')
    fit = smf.gee(formula, groups='participant_id', data=d,
                  family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable()).fit()
    # joint test of familiarity main effect AND familiarity x rule interaction
    indices = [i for i, name in enumerate(fit.params.index)
               if 'feature_familiarity' in name]
    R = np.eye(len(fit.params))[indices]
    test = fit.wald_test(R, scalar=True)
    print(test)
    summary = participant_means(d, ['rule_kind', 'feature_familiarity'])
    return summary, float(test.statistic), float(test.pvalue), len(indices)


def plot_familiarity(summaries):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1), sharey=True)
    x = np.arange(2)
    for ax, (kind, summary) in zip(axes, summaries.items()):
        for i, (fam, label) in enumerate([('familiar', 'Familiar'), ('new', 'Held-out')]):
            s = summary[summary.feature_familiarity == fam].set_index('rule_kind').reindex(['and', 'or'])
            ax.bar(x + (i - .5) * .34, s['mean'] * 100, .34,
                   yerr=1.96 * s.se * 100, capsize=3, label=label)
        ax.set_xticks(x, ['AND', 'OR'])
        ax.set_title('A. Transfer learning' if kind == 'choice' else 'B. Generalization')
        ax.axhline(25 if kind == 'choice' else 50, color='gray', linestyle='--', linewidth=.9)
        ax.set_ylim(0, 105)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .87])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / 'feature_transfer.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    summaries, tests = {}, []
    for kind in ['choice', 'yesno']:
        summary, stat, p, df = analyse_familiarity(load_trials(['transfer'], kind))
        summaries[kind] = summary
        tests.append({'trial_kind': kind, 'chi2': stat, 'df': df, 'p_raw': p})
        print(kind, summary.round(4).to_string(index=False))
    tests = pd.DataFrame(tests)
    tests['p_holm'] = multipletests(tests.p_raw, method='holm')[1]
    print(tests.round(4).to_string(index=False))
    out = ROOT / 'results/tables'
    out.mkdir(parents=True, exist_ok=True)
    tests.to_csv(out / 'feature_transfer_tests.csv', index=False)
    pd.concat([s.assign(trial_kind=k) for k, s in summaries.items()]).to_csv(
        out / 'feature_transfer_summary.csv', index=False)
    plot_familiarity(summaries)
