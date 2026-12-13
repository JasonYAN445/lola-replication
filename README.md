# LOLA for headline experiments

**How much should an editor trust a headline forecast before any readers arrive?**

A greedy policy shows the headline with the highest predicted click-through rate (CTR). An upper confidence bound (UCB) policy learns from incoming clicks. LOLA combines the two. This independent, partial replication of [Ye, Yoganarasimhan and Zheng (2025)](https://doi.org/10.1287/mksc.2024.0990) uses a smaller Qwen model and a seeded split of the Upworthy archive.

I also tried a different use for the forecast. **Can we cut the list of headlines before the experiment starts?** A conformal screening rule removed 25.55% of candidates at a nominal 90% coverage level. The risky cases were the 245 tests left with just one headline. In 91 of them, the screening rule had already discarded every measured winner.

## Run a small example

Use Python 3.10+ with NumPy and pandas. Once the dependencies are available, the demo runs on a CPU, works offline and writes no files. It needs no headlines, model weights or API keys.

```bash
python -m pip install -r requirements.txt
python code/conformal_gate.py --demo
```

The demo calibrates on 19 synthetic experiments and runs UCB, LOLA and their screened versions on four more. The last two have **identical forecasts**. The rule keeps A in both cases. In the fourth experiment, B would have won. Change the rates in [`demo_inputs()`](code/conformal_gate.py) to try your own cases.

## Replication

The [sample builder](code/build_headline_tests.js) groups packages by experiment and image, then keeps groups with an image ID and multiple distinct headlines. It recovers **17,681 headline tests and 77,245 packages**. The [sample counts](results/headline_tests_summary.md) match the paper's reported totals.

I trained a LoRA regression head and adapters on Qwen3-0.6B-Base. On 3,259 held-out tests, the exported forecasts ranked the measured winner first **39.49%** of the time. A uniformly random choice would average 24.06%.

![Simulated clicks relative to UCB. LOLA's gain declines from 9.72% to 1.09%. The greedy forecast falls below UCB at the three largest budgets.](results/headline-policies.svg)

For a test with *K* headlines, the simulator allocates **γ × K impressions**. For each impression, it draws a Bernoulli click using the selected headline's historical CTR. The chart compares mean clicks divided by γ, averaged over tests and three runs. At γ = 50, LOLA gained 9.72% over UCB. At γ = 1,000, the gap narrowed to 1.09%.

The [full simulation results](results/simulation_results_qwen_lora.json) also include explore-and-commit and a policy that uses only the prior-adjusted bound. [How the policies work and how to reproduce the runs](REPRODUCE.md).

## Extension · Screening before the first impression

For each validation test, measure the log gap between the top forecast and the forecast for the measured winner. If several headlines tie for the highest observed CTR, use the smallest gap among them. For a new test, keep every headline within the calibrated gap of the top forecast. Run UCB or LOLA on the survivors, keeping the **original traffic budget**.

| Target coverage | Held-out coverage | Headlines removed | One candidate left | Winner missed in those tests |
| ---: | ---: | ---: | ---: | ---: |
| 95% | 95.43% | 14.95% | 93 | 34 / 93 |
| 90% | 89.66% | 25.55% | 245 | 91 / 245 |
| 80% | 79.78% | 39.04% | 624 | 294 / 624 |

With the 90% target, the threshold was 0.40563. A forecast needed to reach about **two thirds of the top forecast** to stay in the experiment. Screening helped UCB most when traffic was scarce. The change for LOLA was small across all three budgets.

| Budget γ | Screened UCB vs UCB | Screened LOLA vs LOLA |
| ---: | ---: | ---: |
| 100 | +4.57% | +0.08% |
| 400 | +2.91% | +0.16% |
| 1,000 | +1.81% | +0.17% |

These are relative changes in simulated clicks within the [Python screening run](results/conformal_gate.json). The JavaScript replication uses its own random draws and tie handling. Each table compares policies within the same simulator.

**Interpretation.** Coverage measures how often the set contains at least one measured winner across all tests. It says little about the subset where only one headline survives. The validation data also informed checkpoint selection, so the usual independent-calibration guarantee does not directly apply here. These are descriptive simulations based on noisy historical rates. A deployment decision would require fresh calibration data and a live evaluation.

## Sources

- Zikun Ye, Hema Yoganarasimhan and Yufeng Zheng (2025). [LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments](https://doi.org/10.1287/mksc.2024.0990). *Marketing Science*. [Preprint](https://arxiv.org/abs/2406.02611).
- J. Nathan Matias, Kevin Munger, Marianne Aubin Le Quéré and Charles Ebersole (2021). [The Upworthy Research Archive](https://doi.org/10.1038/s41597-021-00934-7). *Scientific Data*. [Data on OSF](https://osf.io/jd64p/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tables here aggregate and filter the archive. The [maintainers](https://upworthy.natematias.com/about-the-archive.html) flag potential randomization issues from June 25, 2013 through January 10, 2014. This replication retains that period to match the original sample definition.
- Qwen Team. [Qwen3-0.6B-Base model card](https://huggingface.co/Qwen/Qwen3-0.6B-Base).

Only code, documentation, a synthetic example and aggregate results are included. See [REPRODUCE.md](REPRODUCE.md) for inputs, settings, tests and limitations.
