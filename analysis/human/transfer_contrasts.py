'''
transfer contrast on human transfer data
takes in the cleaned transfer respones and outputs a table of contrasts between each training group
and the control group for each transfer rule type
'''
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from helpers import ROOT, load_trials


def transfer_contrasts(transfer):
    rows = []
    for rule in ['and', 'or', 'nested']:
        for group in ['AND', 'OR', 'MIX']:
            d = transfer[(transfer.rule_kind == rule) &
                         transfer.group.isin([group, 'CONTROL'])].copy()
            d['trained'] = (d.group == group).astype(int)
            fit = smf.gee('correct ~ trained', groups='participant_id', data=d,
                          family=sm.families.Binomial(),
                          cov_struct=sm.cov_struct.Exchangeable()).fit()
            means = d.groupby(['participant_id', 'group']).correct.mean().groupby('group').mean()
            lo, hi = fit.conf_int().loc['trained']
            rows.append({'rule_kind': rule, 'group': group,
                         'control_accuracy_pct': 100 * means['CONTROL'],
                         'group_accuracy_pct': 100 * means[group],
                         'difference_pp': 100 * (means[group] - means['CONTROL']),
                         'odds_ratio': np.exp(fit.params['trained']),
                         'OR_ci_low': np.exp(lo), 'OR_ci_high': np.exp(hi),
                         'p_raw': fit.pvalues['trained']})
    results = pd.DataFrame(rows)
    results['p_holm'] = multipletests(results.p_raw, method='holm')[1] # accounts for the fact that the more tests you conduct more likely you are to find a significant result by chance
    return results


if __name__ == '__main__':
    results = transfer_contrasts(load_trials(['transfer'], 'choice'))
    out = ROOT / 'results/tables/transfer_contrasts.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(results.round(4).to_string(index=False))
