"""Combine the per-run results into one table with mean and standard deviation.

Reads results/<run>/summary.csv and results/<run>/per_mod_acc.csv for each run and writes
results/three_run_summary.csv. No training needed.

Usage (from the repository root):  python scripts/summarize_runs.py
"""
import os
import pandas as pd

RUNS = ['run1_colab_nov23', 'run2_colab_nov24', 'run3_mac_dec5']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
RESULTS = os.path.join(ROOT, 'results')
QAM16_LEARNED = 50.0   # a run counts as having learned QAM16 if accuracy at SNR >= 0 dB is above this

# Run 1 was saved by an earlier version of the notebook, with different column names.
RENAME = {'model': 'Model', 'params': 'Params', 'overall_pct': 'Overall %',
          'avg_4_18dB_pct': 'Avg 4-18 dB %'}

rows = {}
for i, run in enumerate(RUNS, 1):
    s = pd.read_csv(os.path.join(RESULTS, run, 'summary.csv')).rename(columns=RENAME).set_index('Model')
    pm = pd.read_csv(os.path.join(RESULTS, run, 'per_mod_acc.csv'), index_col=0)
    for model in s.index:
        r = rows.setdefault(model, {'model': model, 'params': int(s.loc[model, 'Params'])})
        r[f'overall_run{i}'] = s.loc[model, 'Overall %']
        r[f'avg_4_18dB_run{i}'] = s.loc[model, 'Avg 4-18 dB %']
        r[f'qam16_run{i}'] = pm.loc['QAM16', model]

df = pd.DataFrame(rows.values()).set_index('model')
n = len(RUNS)
for metric in ['overall', 'avg_4_18dB']:
    cols = [f'{metric}_run{i}' for i in range(1, n + 1)]
    df[f'{metric}_mean'] = df[cols].mean(axis=1)
    df[f'{metric}_sd'] = df[cols].std(axis=1, ddof=1)
qcols = [f'qam16_run{i}' for i in range(1, n + 1)]
df['qam16_learned_runs'] = (df[qcols] > QAM16_LEARNED).sum(axis=1).astype(str) + f'/{n}'

order = (['params'] + [f'overall_run{i}' for i in range(1, n + 1)] + ['overall_mean', 'overall_sd']
         + [f'avg_4_18dB_run{i}' for i in range(1, n + 1)] + ['avg_4_18dB_mean', 'avg_4_18dB_sd']
         + qcols + ['qam16_learned_runs'])
df = df[order].round(2)
df.to_csv(os.path.join(RESULTS, 'three_run_summary.csv'))
print(df.to_string())

# QAM16 accuracy per run and model: shows which models learn QAM16 reliably
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 4.8))
w = 0.8 / n
x = np.arange(len(df))
for i in range(n):
    vals = df[f'qam16_run{i + 1}'].values
    bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=f'Run {i + 1}')
    ax.bar_label(bars, fmt='%.0f', fontsize=8, padding=2)
ax.axhline(QAM16_LEARNED, color='grey', ls=':', lw=1)
ax.set_xticks(x, [f'{m}\n({k} learned)' for m, k in zip(df.index, df['qam16_learned_runs'])], fontsize=9)
ax.set_ylabel('QAM16 accuracy at SNR ≥ 0 dB (%)'); ax.set_ylim(0, 105)
ax.set_title('QAM16 accuracy in each of the three runs')
ax.legend(); ax.grid(axis='y', alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, 'qam16_by_run.png'), dpi=200)
