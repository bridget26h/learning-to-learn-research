'''
create tables for report
'''
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / 'results/tables'
MODELS = ['independent', 'feature', 'operator', 'joint']


def write_comparison():
    c = pd.read_csv(TABLES / 'model_comparison.csv').set_index('model').loc[MODELS]
    c['gain_loglik'] = c.pooled_loglik - c.loc['independent', 'pooled_loglik']
    rows = [r'\begin{table*}[t]', r'\centering',
            r'\caption{Pooled model comparison. Log-likelihood gains and $\Delta$BIC are relative to the independent model. Lower BIC indicates a preferred fit after the complexity penalty.}',
            r'\label{tab:model-comparison}', r'\begin{tabular}{lrrrrr}', r'\hline',
            r'Model & $k$ & $w_{\mathrm{Op}}$ & $w_{\mathrm{Dim}}$ & $\Delta\log L$ & $\Delta$BIC \\', r'\hline']
    for m, r in c.iterrows():
        rows.append(f'{m.capitalize()} & {int(r.free_params)} & {r.pooled_wOp:g} & {r.pooled_wDim:g} & {r.gain_loglik:.2f} & {r.pooled_delta_bic:.2f} ' + r'\\')
    rows += [r'\hline', r'\end{tabular}', r'\end{table*}']
    (TABLES / 'report_model_comparison.tex').write_text('\n'.join(rows)+'\n')
    print(c[['free_params','pooled_wOp','pooled_wDim','gain_loglik','pooled_delta_bic']].round(3))


def write_recovery():
    r = pd.read_csv(TABLES / 'recovery_model_comparison.csv')
    winners = r.loc[r.groupby(['true_model','repeat']).pooled_delta_bic.idxmin()]
    counts = pd.crosstab(winners.true_model, winners.fitted_model).reindex(index=MODELS, columns=MODELS, fill_value=0)
    totals = r.groupby('true_model').repeat.nunique()
    rows = [r'\begin{table*}[t]', r'\centering',
            r'\caption{Pooled model recovery. Entries show the number of simulated datasets for which each fitted model had the lowest BIC, out of three repetitions per generating model.}',
            r'\label{tab:model-recovery}', r'\begin{tabular}{lrrrr}', r'\hline',
            r'Generating model & Independent & Feature & Operator & Joint \\', r'\hline']
    for m in MODELS:
        rows.append(m.capitalize()+' & '+' & '.join(f'{counts.loc[m,f]}/{totals[m]}' for f in MODELS)+' '+r'\\')
    rows += [r'\hline', r'\end{tabular}', r'\end{table*}']
    (TABLES / 'report_model_recovery.tex').write_text('\n'.join(rows)+'\n')
    print(counts)


if __name__ == '__main__':
    write_comparison()
    write_recovery()
