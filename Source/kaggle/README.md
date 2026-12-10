# Running the experiments on Kaggle

Each experiment has one notebook. A notebook only calls the scripts in `experiments/`, then builds the
tables and figures and zips the results. Times below are for a Kaggle Tesla T4 GPU or Kaggle CPU.

## 1. One-time setup

1. Zip the `Source` folder into `Source.zip`.
2. On Kaggle, go to **Datasets → New Dataset**, upload `Source.zip` and create the dataset (e.g. `mixup-source`).
   After every code change, open that dataset → **New Version** → upload the new `Source.zip`.

## 2. Steps common to every notebook

1. **Code → New Notebook → File → Import Notebook**, then pick the `.ipynb` file from this folder.
2. In the right-hand panel:
   - **Accelerator**: GPU T4 or None (CPU), as given in the "Hardware" column below.
   - **Internet**: On, to download the data.
   - **Add Input**: the `mixup-source` dataset, plus any extra input listed in the table.
3. **Save Version → Save & Run All (Commit)**. Kaggle runs it in the background; you can close the browser.
4. When it finishes, download the `.zip` file from the **Output** tab. It holds the logs, summary tables and
   figures (no model weights). Our own results are linked in the [main README](../../README.md).

Kaggle stops a session after 12 hours; the long training notebooks stop themselves before that and save
a checkpoint.

## 3. Main notebooks

| Notebook | Experiment | Hardware | Extra input / what to set | Time (estimate) | Output |
|---|---|---|---|---|---|
| `exp32_full.ipynb` | 3.2 CIFAR-10/100 | GPU | Set `RUN_TRAINING = True` and choose the runs of the session (see below) | ~2.3 h per PreAct ResNet-18 run; WRN-28-10 needs more than one session | `results_logs.zip` |
| `exp33_speech.ipynb` | 3.3 Speech Commands | GPU | – | ~48 min per VGG-11 run | `results_logs.zip` |
| `exp34_noisy.ipynb` | 3.4 Corrupted labels | GPU | Set `NOISE` (0.2, 0.5 or 0.8): one noise level per session | ~6–8 h per noise level | `results_logs.zip` |
| `exp35_adversarial.ipynb` | 3.5 Adversarial examples | GPU | Add Input: the 3.2 output with the CIFAR-100 models (`final_model.pt`) | ~10 min PreAct, ~1 h WRN (1 trial) | `exp35_results.zip` |
| `exp36_uci.ipynb` | 3.6 UCI | CPU | – | 1–1.5 h | `exp36_results.zip` |
| `exp36_ucr.ipynb`, `exp36_ucr_e100.ipynb` | Extension: UCR time series | CPU | Add Input: the UCR dataset you uploaded (see Sec. 4) | 10–20 min each | `results_exp36_ucr*.zip` |
| `exp36_improve.ipynb` | Improvement I1: ramped α | CPU | – | ~3.5 h | `exp36_improve_results.zip` |
| `exp37_gan.ipynb` | 3.7 GAN | GPU or CPU | – | 10–14 min per run on a T4, 4 runs in parallel | `exp37_results.zip` |
| `exp38_ablation.ipynb` | 3.8 Ablation | GPU | Set `ACCOUNT`: each Kaggle account runs its own share of the 44 cells | ~2.3 h per cell | `exp38_logs.zip` |

**Choosing the 3.2 runs.** In the configuration cell of `exp32_full.ipynb`, each `SESSION_*` variable
selects part of the grid (2 datasets × 3 models × ERM/mixup × seeds 0–2); `None` selects every value.
One run of WideResNet-28-10 is longer than a session, so split the grid over several sessions, e.g.:

```python
SESSION_DATASETS = ['cifar100']           # 'cifar10', 'cifar100' or None
SESSION_MODELS = ['preact_resnet18']      # 'preact_resnet18', 'wideresnet28_10', 'densenet_bc190' or None
SESSION_METHODS = None                    # ['erm'], ['mixup'] or None
SESSION_SEEDS = [0]                       # subset of [0, 1, 2] or None
RUN_TRAINING = True
```

Helper notebooks:

- `exp32_smoke.ipynb`: measures the time per epoch before launching 3.2.
- `intro_between.ipynb`: builds the opening example of the video from the 3.2 models.

## 4. UCR data (only for `exp36_ucr*.ipynb`)

timeseriesclassification.com blocks scripted downloads, so the data must be downloaded by hand once:

1. In a browser, download the three archives:
   - <https://www.timeseriesclassification.com/aeon-toolkit/ECG200.zip>
   - <https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip>
   - <https://www.timeseriesclassification.com/aeon-toolkit/FordA.zip>
2. On Kaggle, **Upload** the three files as one dataset, then add it to the notebook with Add Input.

The other datasets (CIFAR, Speech Commands, UCI) are downloaded by the notebooks.
