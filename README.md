# Reproducing *mixup: Beyond Empirical Risk Minimization* (ICLR 2018)

Experiment code for the CSC14005 Introduction to Machine Learning course project (HCMUS).
Paper: Zhang, Cisse, Dauphin, Lopez-Paz, ICLR 2018 ([arXiv:1710.09412](https://arxiv.org/abs/1710.09412)).
Full report: `Report.pdf`. Experiment code: [`Source/`](Source/). Manim code for the video and how to render it:
[`Visualization/README.md`](Visualization/README.md).

## 1. What we did against the project requirements

We reproduce 7 of the 8 experiments of the paper (Sections 3.2–3.8). Each experiment has one script in
`experiments/`, one Kaggle notebook in `kaggle/` and its own section in the report.

| Paper section            | What we ran                                                                                                           | Report |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------- | ------ |
| 3.1 ImageNet             | **Not reproduced**: beyond the free Kaggle GPU budget (reasons in Sec. 8.1)                                     | –     |
| 3.2 CIFAR-10/100         | PreAct ResNet-18, WideResNet-28-10; ERM vs mixup (α = 1), 200 epochs. DenseNet-BC-190 is implemented but not trained | 8.5    |
| 3.3 Speech Commands      | LeNet, VGG-11; ERM vs mixup (α = 0.1, 0.2), 3 seeds                                                                  | 8.6    |
| 3.4 Corrupted labels     | CIFAR-10, 20/50/80% noise; ERM, dropout, mixup, mixup + dropout                                                       | 8.7    |
| 3.5 Adversarial examples | FGSM, I-FGSM, white-box and black-box, on our CIFAR-100 models from 3.2 instead of ImageNet                           | 8.8    |
| 3.6 UCI tabular data     | 2×128 MLP, ERM vs mixup, raw and standardized features, 10 seeds                                                     | 8.9    |
| 3.7 GAN                  | 25-Gaussian grid, 8-Gaussian ring; ERM GAN vs mixup GAN, 5 seeds                                                      | 8.10   |
| 3.8 Ablation             | 22 variants × 2 weight decays (the 44 cells of Table 5)                                                              | 8.11   |

Other requirements of the practical part:

- **Fixed seeds**: every script takes `--seed`. The seed controls initialization, mini-batch order,
  augmentation, the λ of mixup, the noisy labels (3.4) and the train/test split (UCI).
  Seeds used: Table 10 of the report; how seeds are handled: Sec. 8.3.
- **Recorded environment**: every run writes a `config.json` with its configuration, library versions
  and GPU.
- **Code analysis**: Sec. 9 of the report.
- **Comparison with the paper**: Sec. 8 of the report.

## 2. Extensions (bonus)

Details in Sec. 10 of the report (Table 28).

| Bonus category                     | What we added                                                                                                                                                                                                                                                                                    | Report               |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------- |
| Datasets outside the paper         | Three UCR time-series datasets (ECG200, ECG5000, FordA) and a seventh UCI dataset                                                                                                                                                                                                                | 8.9, 8.9.5, 10.3     |
| Hyperparameter sensitivity         | α sweep and 100-epoch training on UCI/UCR; ε ∈ {1, 2, 4, 8}/255 for the adversarial attacks                                                                                                                                                                                                   | 8.8, 8.9, 10.1, 10.3 |
| Experiments that probe limitations | A second architecture (WideResNet-28-10) for the adversarial attacks; training error against the true labels under label noise; discriminator saturation rate and generator gradient norm during GAN training; LeNet failing to train at lr 3e-3 (extra FP32 and lr 1e-3 runs to find the cause) | 8.6, 8.7, 10.1, 10.2 |
| Improvement to the method          | Ramped α (improvement I1): ERM for the first 30% of the epochs, then α grows linearly to its target value. Tested on UCI                                                                                                                                                                       | 7.3                  |

**Results.** The logs, summary tables and figures of all our runs are on Google Drive:
[mixup results](https://drive.google.com/drive/folders/1txqAGRGg3f5wNw-lvZUy_7r6YG6Kz0g4?usp=drive_link).

## 3. Installation

Requires Python ≥ 3.11 and conda.

```bash
cd Source
conda env create -f environment.yml
conda activate mixup
python -m pytest tests -q        # checks the code on CPU with synthetic data, under 1 minute
```

- Without conda: `pip install -r Source/requirements.txt`.
- On a machine with an NVIDIA GPU, reinstall the CUDA build of torch with the command from
  [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/).
- Kaggle already provides torch and torchvision, so nothing needs to be installed there.

## 4. Running the experiments

**On Kaggle** (how we produced the results in the report): see [`Source/kaggle/README.md`](Source/kaggle/README.md).

**Locally**: the notebooks only call the scripts in `experiments/`, so running a script directly gives
the same result. Every script has `--help`. Examples, run from the `Source` folder:

```bash
python experiments/exp32_cifar.py --dataset cifar10 --model preact_resnet18 --alpha 1 --seed 0
python experiments/exp33_speech.py --model vgg11 --alpha 0.2
python experiments/exp34_noisy.py --noise-rate 0.5 --alpha 32
python experiments/exp35_adversarial.py --dataset cifar100 --runs-root results
python experiments/exp36_uci.py --data-dir ./data
python experiments/exp37_gan.py --suite --datasets grid25 ring8 --alphas 0 0.2 --seeds 0 1 2 3 4
python experiments/exp38_ablation.py --variant mixup --wd 1e-4 --seed 0
```

Each run writes to `Source/results/<run name>/`:

- `config.json`: configuration and environment.
- `history.csv`: one row per epoch.
- `summary.json`: best error, last-epoch error and median of the last 10 epochs.
- `last.pt`: checkpoint. Running the same command again resumes from the last completed epoch.

## 5. Folder structure

```
Source/
  core/          shared core: mixup (λ, pairing, mixing, loss), training loop,
                 learning-rate schedules, FGSM/I-FGSM, seeding, logging, checkpoints
  cifar/         CIFAR data and models (PreAct ResNet-18, WRN-28-10, DenseNet-BC-190)
  experiments/   one run script (exp3x_*.py) and one report script (exp3x_report.py) per Sec. 3.x
  kaggle/        Kaggle notebooks, one per experiment
  tests/         tests, run on CPU with synthetic data
```

## 6. References

- Authors' official code: [https://github.com/facebookresearch/mixup-cifar10](https://github.com/facebookresearch/mixup-cifar10) (CIFAR) and
  [https://github.com/hongyi-zhang/mixup](https://github.com/hongyi-zhang/mixup) (GAN). Where our code differs from the paper or the official
  code is described in Sec. 8 of the report.
- Zhang et al. (2017), *Understanding deep learning requires rethinking generalization*: label-noise protocol.
