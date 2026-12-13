# Running the experiments

All commands run from the repository root. The demo and tests need only the packages in [requirements.txt](requirements.txt). The archive pipeline also needs Node.js. Only the optional Qwen step requires model weights and a GPU.

## 1. Try the screening rule

```bash
python -m pip install -r requirements.txt
python code/conformal_gate.py --demo
python -m unittest discover -s tests -v
```

The synthetic inputs use three candidates per test. The 18th of the 19 sorted calibration scores equals log(1.5). At α = 0.10 the demo keeps every forecast at or above two thirds of the largest one. The four sets should be `ABC`, `AB`, `A` and `A`. The measured winners are C, B, A and B, respectively. This hand-built example illustrates a failure case. Its success rate has no statistical interpretation.

## 2. Build the sample and split

Obtain the three package files from the [Upworthy Research Archive on OSF](https://osf.io/jd64p/). Review the [data notes and randomization warning](https://upworthy.natematias.com/about-the-archive.html). The sample counts refer to these filenames.

```text
upworthy-archive-exploratory-packages-03.12.2020.csv
upworthy-archive-confirmatory-packages-03.12.2020.csv
upworthy-archive-holdout-packages-03.12.2020.csv
```

Place the files in `data/` or pass their directory as the last argument to the builder.

```bash
node code/build_headline_tests.js
node code/simulate.js --split-only
```

The builder creates `data/headline_tests.csv` and `data/headline_tests_summary.md`. The splitter sorts experiment-image IDs, shuffles them with seed 2025 and assigns whole tests to a 70/10/20 split. It labels validation and test groups whose **every headline** also occurs in training as `val_dup` and `test_dup`. The filtered splits may still share individual headlines with training.

| Split | Initially assigned | Excluded | Used for policy evaluation or fitting |
| --- | ---: | ---: | ---: |
| Training | 12,377 | 0 | 12,377 |
| Validation | 1,768 | 156 | 1,612 |
| Test | 3,536 | 277 | 3,259 |

The splitter writes `data/splits.csv`. Preserve the row order in the sample. The prediction key pairs `test_id` with the zero-based row index `idx` within that test.

### CPU baseline using real headlines

```bash
node code/simulate.js 3
```

With no prediction file, the simulator fits a hashed unigram and bigram model on the training set. It writes `data/simulation_results_bow.json` and a Markdown report. The Qwen results in this repository use the following optional path.

## 3. Produce the Qwen predictions

Use a CUDA installation of [PyTorch](https://pytorch.org/get-started/locally/) with bfloat16 support, plus [Transformers](https://huggingface.co/docs/transformers/) and [PEFT](https://huggingface.co/docs/peft/). The script uses the [Transformers 5.5 causal mask interface](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/masking_utils.py). The exact original GPU package versions were not recorded. The following setup is a starting point.

```bash
python -m pip install "transformers==5.5.0" peft
hf download Qwen/Qwen3-0.6B-Base --local-dir models/Qwen3-0.6B-Base
python code/qwen_predictor.py lora --model models/Qwen3-0.6B-Base --tag qwen_lora --include-val-duplicates --epochs 2 --rank 8 --lr 2e-4 --head_lr 1e-3 --lam 1 --tests_per_batch 16 --freeze_layers 14 --evals_per_epoch 4 --seed 2025
```

Model loading uses local files only. You can pass an existing model directory instead of downloading another copy. The model caches frozen-layer activations under `data/cache/` and needs enough host memory for the full sample. The training target is 100 times observed CTR. The loss adds equally weighted squared error on within-test deviations. Validation top-1 accuracy selects the checkpoint, with lower squared error breaking ties. The recorded checkpoint was step 1,158, about 1.5 epochs.

**Historical split detail.** The saved training metrics match the original validation and test groups before duplicate filtering. The flag `--include-val-duplicates` recreates that checkpoint selection convention for validation only. Omit it for a new fit with filtered validation. Evaluation always uses the filtered split. Using the saved forecasts, top-1 accuracy was 1,418 / 3,536 (40.10%) before filtering and 1,287 / 3,259 (39.49%) after filtering. Top-1 uses the first maximum on ties. Of the 3,259 tests, 1,402 shared no headlines at all with training.

The output `data/pred_qwen_lora.csv` contains `test_id,idx,pred` for every candidate. Values are in probability units with a floor of 0.0001. The original weights and row-level predictions are excluded. A fresh GPU fit can change the forecasts.

## 4. Simulate the main policies

```bash
node code/simulate.js 3 data/pred_qwen_lora.csv
```

The argument `3` specifies independent simulation repetitions. The script tunes policies on the filtered validation split, then evaluates the test split. It saves JSON and Markdown in `data/`. The reference values are in [results/simulation_results_qwen_lora.json](results/simulation_results_qwen_lora.json).

For a headline with *n* impressions, *s* clicks and a forecast *p*, let *m* denote the number of prior impressions. At round *t* the two bounds are

```text
U1 = s/n + a sqrt(log(t)/n)                         (infinity if n = 0)
U2 = (s + m p)/(n + m) + a sqrt(log(t)/(n + m))
```

| Policy | Decision rule | Recorded choice |
| --- | --- | --- |
| Explore and commit | Cycle through headlines, then choose the best observed CTR | 30% exploration |
| UCB | Maximize U1 | a = 0.06 |
| Greedy predictor | Choose the highest forecast throughout | Fixed |
| LOLA | Maximize min(U1, U2) | a = 0.10, m = 1,400 |
| UCB with priors | Maximize U2 | Same a and m as LOLA |

The **clicks per period** metric is the mean of total clicks divided by γ across repetitions and tests. Each test receives γ times its original headline count in impressions. For example, a four-headline test with γ = 100 receives 400 impressions. Eight clicks contribute 0.08 to the reported metric, while the simulated CTR is 0.02.

## 5. Screen the candidates

```bash
python code/conformal_gate.py --sets-only
python code/conformal_gate.py 3
```

The first command checks the sets on CPU without writing results. The second also runs the policies and writes `data/conformal_gate.json`. Compare it with [the recorded pilot](results/conformal_gate.json).

1. For every candidate compute `gap = log(max forecast) - log(forecast)`. For each validation test take the smallest gap among all measured CTR maximizers.
2. With *n* calibration scores, use the one-based order statistic `ceil((n + 1)(1 - α))`. If the rank exceeds *n*, keep all candidates.
3. On each held-out test, keep all gaps at or below this threshold. A set of size one assigns every impression to its sole surviving headline. Otherwise, run the chosen bandit on the survivors with the original traffic budget.

The pilot fixes the UCB and LOLA coefficients to the recorded values above. The symbol α controls screening, separately from the exploration coefficient *a*. The oracle uses the highest measured CTR. The traffic statistic counts impressions away from the first measured maximizer. Coverage accepts any tied winner.

Split-conformal coverage relies on exchangeability and a scoring rule fixed independently of calibration. The historical pilot reused validation observations for checkpoint selection and calibration. For a prospective evaluation, reserve a separate calibration split and check performance under time drift.

## What was verified

The data builder, split assignments, main simulation and screening results were rerun against the saved local inputs and forecasts. The checks used Node.js 25.8.0, Python 3.13.5, NumPy 2.1.3 and pandas 2.2.3. The GPU training step was not rerun for this release.

The [README chart](results/headline-policies.svg) is generated from the committed main simulation JSON using only the Python standard library.

```bash
python code/plot_results.py
```
