# ELG 5255 Group 3: Automatic Modulation Classification (RadioML2016.10a)

We rebuild the two models from Wang et al. (2021), HMF-I and HMF, and extend HMF with an
SNR-aware gate and a Transformer. We compare all five models on RadioML2016.10a
(11 modulations, SNR −20 to 18 dB, 2×128 I/Q samples per example).

## Files

| File                            | What it is                                                                        |
| ------------------------------- | --------------------------------------------------------------------------------- |
| `ELG5255_AMC.ipynb`             | Main notebook: data, input features, all 5 models, training, every plot and table |
| `scripts/summarize_runs.py`     | Combines the three runs into `results/three_run_summary.csv` (mean, SD, QAM16 success count) and `results/qam16_by_run.png`; no training needed |
| `scripts/plot_confusion_from_weights.py` | HMF vs HMF + Gate confusion matrices from a run's saved weights (made for run 2: `results/run2_colab_nov24/confusion_hmf_vs_gate.png`) |
| `scripts/recompute_run_from_weights.py` | Recomputes a run's test results and plots from its saved weights by running the notebook's evaluation cells |
| `results/run1_colab_nov23/`     | Run 1 (Google Colab GPU): plots and tables. Made with an earlier version of the notebook (same models, different table layout); no weights saved |
| `results/run2_colab_nov24/`     | Run 2 (Google Colab GPU): plots, tables and trained weights (`.weights.h5`)       |
| `results/run3_mac_dec5/`        | Run 3 (Mac, Apple GPU): plots, tables and trained weights                         |
| `results/lr1e-2_check/`, `results/rescale_check/` | Side checks on HMF-I: the paper's learning rate (0.01), and raw vs normalized input. The code for these checks is not in this repository |


## Models

| Model | Source | Idea |
|---|---|---|
| HMF-I (Wang) | Wang et al. (benchmark) | I/Q input → MD-CNN → LSTM → classifier |
| HMF (Wang) | Wang et al. (benchmark) | Adds a second input, r⁴ (signal raised to the 4th power), with its own MD-CNN; both join into one LSTM |
| **HMF + Gate** | **Ours (proposed)** | Separate LSTM per branch; the model estimates the SNR and uses it to turn the r⁴ branch down on noisy signals |
| HMF + Transformer | Ours (ablation) | HMF with the LSTM replaced by a small Transformer encoder |
| HMF + Gate + Transf. | Ours (ablation) | Gate and Transformer together |

## Results (test set, 3 runs, seed 42)

Mean ± standard deviation over the three runs. "QAM16 learned" counts the runs where QAM16
accuracy at SNR ≥ 0 dB was above 50%. Regenerate with `python scripts/summarize_runs.py`.

| Model | Params | Overall % | Avg 4–18 dB % | QAM16 % at SNR ≥ 0 (runs 1 / 2 / 3) | QAM16 learned |
|---|---|---|---|---|---|
| HMF-I (Wang), paper's reported result | 229,733 | 59.65 | — | — | — |
| HMF (Wang), paper's reported result | 376,183 | 60.40 | 90.99 | — | — |
| HMF-I (Wang), our build | 215,397 | 57.40 ± 0.13 | 83.83 ± 0.31 | 0.8 / 1.7 / 1.0 | 0/3 |
| HMF (Wang), our build | 376,047 | 59.15 ± 1.63 | 88.01 ± 3.26 | 87.7 / 87.0 / 0.1 | 2/3 |
| **HMF + Gate (proposed)** | 445,976 | **60.14 ± 0.34** | 91.57 ± 0.31 | 87.8 / 89.1 / 89.6 | **3/3** |
| HMF + Transformer | 548,675 | 59.58 ± 2.52 | 89.50 ± 4.04 | 88.6 / 93.8 / 0.1 | 2/3 |
| HMF + Gate + Transf. | 872,832 | 60.02 ± 0.95 | **91.65 ± 0.97** | 90.6 / 89.3 / 76.8 | 3/3 |

Paper numbers are from Wang et al., Table 1 and Sec. 4.5 (their HMF-I has no 4–18 dB figure).

## How to run

1. Get the dataset `RML2016.10a_dict.pkl` (DeepSig RadioML 2016.10a; the course link or
   https://www.deepsig.ai/datasets) and put it at `RML2016.10a/RML2016.10a_dict.pkl` in this folder.
   The folder is in `.gitignore`, so it won't be pushed.
2. Install: `pip install tensorflow numpy pandas matplotlib scikit-learn`
   (on a Mac, also `tensorflow-metal` for the GPU).
3. Open `ELG5255_AMC.ipynb` and run all cells. On a GPU, all 5 models take about 2–4 hours.
   Set `QUICK_RUN = True` in the config cell for a 3-epoch smoke test.

To check results without retraining, build a model with the notebook's `build_*` functions and
call `model.load_weights('results/run2_colab_nov24/<name>.weights.h5')`.

## Reference

N. Wang, Y. Liu, L. Ma, Y. Yang and H. Wang, "Multidimensional CNN-LSTM Network for Automatic
Modulation Classification," *Electronics*, vol. 10, 1649, 2021.

## Use of AI

We designed the method (Wang et al. baselines plus the SNR-aware gate and Transformer). We used Claude to help write, debug, generate plots and cover knowledge gaps . We wrote part of the initial code, setup experiments, checked the results and did the analysis, including the extra tests on HMF-I's QAM16 failure.
