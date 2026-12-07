"""Recompute a run's test results and plots from its saved weights (no training).

Runs the notebook's own cells: data, features and models first, then the evaluation cells
(accuracy vs SNR, summary table, confusion, per-class, gate analysis, SVM/RF heads,
results.json). Training time and epochs are copied from the run's existing results.json.
The training-curve plot is left as is, because it needs the training history.

WARNING: this overwrites the run's CSVs, plots and results.json. Back them up first, and only
trust the output if it matches the saved results (run 2 does on CPU; run 3 does not, see README).

Usage (from the repository root):
    python scripts/recompute_run_from_weights.py path/to/RML2016.10a_dict.pkl run3_mac_dec5
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
os.chdir(ROOT)                    # results/, the notebook and the dataset are found from here
data_path, run = sys.argv[1], sys.argv[2]
run_dir = os.path.join('results', run)
old = json.load(open(os.path.join(run_dir, 'results.json')))

cells = json.load(open('ELG5255_AMC.ipynb', encoding='utf-8'))['cells']
g = {'OUT_DIR': run_dir}

def run_cells(ids):
    for i in ids:
        src = ''.join(cells[i]['source'])
        if i == 3:
            src = src.replace("open(DATA_PATH", f"open({data_path!r}")
        exec(compile(src, f'notebook cell {i}', 'exec'), g)

# setup: imports, config, data, split, features, model code, experiment table
run_cells([0, 2, 3, 4, 6, 7, 9, 11, 13])

trained, results = {}, {}
for name, (build, keys, multi) in g['EXPERIMENTS'].items():
    model = build()
    # same file name the notebook's train() uses for its checkpoint
    wfile = name.replace(' ', '_').replace('.', '').replace('(', '').replace(')', '') + '.weights.h5'
    model.load_weights(os.path.join(run_dir, wfile))
    pred = g['predict'](model, name, g['IN_te']).argmax(1)
    trained[name] = model
    results[name] = {'pred': pred, 'params': model.count_params(),
                     'train_time_s': old[name]['train_time_s'], 'epochs': old[name]['epochs']}
    print(f"{name}: test acc = {(pred == g['Y_te']).mean():.4f} (was {old[name]['overall']:.4f})", flush=True)
g.update(trained=trained, results=results, histories={})

# evaluation cells (18 = training curves, skipped)
run_cells([15, 16, 17, 19, 20, 21, 22, 23])
print(g['summary'].to_string())
