"""Confusion matrices for HMF (Wang) vs HMF + Gate from saved weights (no training).

Runs the notebook's own data, feature and model cells, so the test split and the
architectures are exactly the ones used for training, then loads a run's weights.

Usage (from the repository root):
    python scripts/plot_confusion_from_weights.py [path/to/RML2016.10a_dict.pkl] [run folder name]
Defaults: RML2016.10a/RML2016.10a_dict.pkl and run2_colab_nov24.
Only use runs whose weights reproduce on your hardware (run 3 does not on CPU; see README).
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
os.chdir(ROOT)                    # results/, the notebook and the dataset are found from here
data_path = sys.argv[1] if len(sys.argv) > 1 else 'RML2016.10a/RML2016.10a_dict.pkl'
run = sys.argv[2] if len(sys.argv) > 2 else 'run2_colab_nov24'
run_dir = os.path.join('results', run)

# Notebook cells: imports, config, load, split, features, MD-CNN/heads, HMF builders, gated builder
NOTEBOOK_CELLS = [0, 2, 3, 4, 6, 7, 9, 11]
cells = json.load(open('ELG5255_AMC.ipynb', encoding='utf-8'))['cells']
g = {'OUT_DIR': run_dir}
for i in NOTEBOOK_CELLS:
    src = ''.join(cells[i]['source'])
    if i == 3:   # point the loader at the dataset given on the command line
        src = src.replace("open(DATA_PATH", f"open({data_path!r}")
    exec(compile(src, f'notebook cell {i}', 'exec'), g)

from sklearn.metrics import confusion_matrix

Y_te, S_te, IN_te, mods = g['Y_te'], g['S_te'], g['IN_te'], g['mods']
x = {'iq': IN_te['iq'], 'r4': IN_te['r4']}
import pandas as pd
MODELS = [('HMF (Wang)', g['build_hmf'], 'HMF_Wang.weights.h5', False, 'HMF (Wang)'),
          ('HMF + Gate (ours)', lambda: g['build_gated']('lstm', gate=True), 'HMF_+_Gate.weights.h5', True, 'HMF + Gate')]

mask = S_te >= 0
fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))
for ax, (name, build, wfile, multi, csv_col) in zip(axes, MODELS):
    model = build()
    model.load_weights(os.path.join(run_dir, wfile))
    out = model.predict(x, batch_size=2048, verbose=0)
    pred = (out['mod'] if multi else out).argmax(1)
    cm = confusion_matrix(Y_te[mask], pred[mask], labels=range(len(mods)), normalize='true')
    q16 = mods.index('QAM16')
    print(f'{name}: acc SNR>=0 = {100 * (pred[mask] == Y_te[mask]).mean():.2f}%  '
          f'QAM16 = {100 * cm[q16, q16]:.1f}%  QAM16->QAM64 = {100 * cm[q16, mods.index("QAM64")]:.1f}%')
    saved = pd.read_csv(os.path.join(run_dir, 'per_mod_acc.csv'), index_col=0)[csv_col].loc[mods].values
    diff = 100 * np.diag(cm) - saved
    print('   per-class minus saved per_mod_acc.csv:', dict(zip(mods, diff.round(1))))

    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(mods)):
        for j in range(len(mods)):
            if cm[i, j] >= .01:
                ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if cm[i, j] > .5 else 'black')
    # outline the QAM16 / QAM64 block
    ax.add_patch(plt.Rectangle((q16 - .5, q16 - .5), 2, 2, fill=False, ec='crimson', lw=2.5))
    ax.set_xticks(range(len(mods)), mods, rotation=90, fontsize=10)
    ax.set_yticks(range(len(mods)), mods, fontsize=10)
    ax.set_xlabel('Predicted', fontsize=11); ax.set_ylabel('True', fontsize=11)
    ax.set_title(f'{name}: QAM16 accuracy {100 * cm[q16, q16]:.0f}%', fontsize=13)

fig.suptitle(f'Confusion matrices on the test set, SNR ≥ 0 dB ({run.split("_")[0]})', fontsize=14)
plt.tight_layout()
out_png = os.path.join(run_dir, 'confusion_hmf_vs_gate.png')
plt.savefig(out_png, dpi=200)
print('saved', out_png)
