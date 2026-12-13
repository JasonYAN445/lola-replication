"""Conformal screening for headline experiments, with a small CPU-only example.

A headline survives if its log-prediction gap to the top forecast is at most
the calibrated threshold. The budget is based on the original set of arms.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "data"
GAMMAS = (100, 400, 1000)
ALPHAS = (0.05, 0.10, 0.20)
UCB_ALPHA, LOLA_ALPHA, NAUX = 0.06, 0.10, 1400


def read_inputs(directory):
    """Read local outputs of the builder, splitter and Qwen predictor."""
    d = pd.read_csv(
        directory / "headline_tests.csv", usecols=["test_id", "created_at", "impressions", "clicks"]
    )
    d["idx"] = d.groupby("test_id").cumcount()
    d["ctr"] = d.clicks / d.impressions.clip(lower=1)
    d.loc[d.impressions == 0, "ctr"] = 0.0
    d["year"] = d.created_at.str[:4]
    pred = pd.read_csv(directory / "pred_qwen_lora.csv")
    d = d.merge(pred, on=["test_id", "idx"], how="left", validate="one_to_one")
    if len(d) != len(pred) or not np.isfinite(d.pred).all():
        raise ValueError("Expected one finite prediction per headline")
    splits = pd.read_csv(directory / "splits.csv")
    d = d.merge(splits, on="test_id", how="left", validate="many_to_one")
    if d.split.isna().any():
        raise ValueError("Missing test assignment")
    return d.loc[d.split.isin(["val", "test"])].copy()


def demo_inputs():
    """Construct 19 calibration tests and four worked examples, all synthetic."""
    rows = []

    def add(name, split, predicted, measured):
        for idx, (p, c) in enumerate(zip(predicted, measured)):
            rows.append((name, idx, split, p, c))

    # For alpha 0.10, the 18th of 19 calibration scores is log(1.5).
    ratios = [1.0] * 10 + [1.05, 1.09, 1.13, 1.17, 1.22, 1.28, 1.36, 1.50, 2.0]
    for i, ratio in enumerate(ratios):
        add(f"cal-{i:02}", "val", [0.03, 0.03 / ratio, 0.01], [0.02, 0.04, 0.01])
    # Each list gives rates for candidates A, B and C in that order.
    add("1. Keep all", "test", [0.030, 0.026, 0.022], [0.022, 0.026, 0.031])
    add("2. Keep two", "test", [0.030, 0.024, 0.012], [0.023, 0.031, 0.010])
    add("3. One, correct", "test", [0.030, 0.014, 0.011], [0.032, 0.011, 0.014])
    add("4. One, wrong", "test", [0.030, 0.014, 0.011], [0.012, 0.032, 0.014])
    return pd.DataFrame(rows, columns=["test_id", "idx", "split", "pred", "ctr"])


def prepare(d):
    """Compute the screening rule from predictions. Outcomes only label winners."""
    if d.duplicated(["test_id", "idx"]).any() or not np.isfinite(d.pred).all():
        raise ValueError("Each candidate needs one finite forecast")
    if not d.ctr.between(0, 1).all():
        raise ValueError("Observed click rates must lie in [0, 1]")
    if d.groupby("test_id").split.nunique().max() != 1:
        raise ValueError("An experiment may only belong to one split")
    d = d.copy()
    lp = np.log(d.pred.clip(lower=1e-4))
    d["gap"] = lp.groupby(d.test_id).transform("max") - lp
    d["is_best"] = d.ctr == d.groupby("test_id").ctr.transform("max")
    val = d.loc[d.split == "val"]
    test = d.loc[d.split == "test"].copy()
    if val.empty or test.empty:
        raise ValueError("Both validation and evaluation tests are required")
    return val, test


def scores(d):
    """A test is covered if at least one measured CTR maximizer survives."""
    return d.loc[d.is_best].groupby("test_id").gap.min()


def threshold(calibration_scores, alpha):
    """Use the finite-sample split-conformal rank. Rank n+1 keeps every arm."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    ordered = np.sort(np.asarray(calibration_scores))
    n = len(ordered)
    if not n or not np.isfinite(ordered).all():
        raise ValueError("Provide finite, non-empty calibration scores")
    rank = math.ceil((n + 1) * (1 - alpha))
    return float(ordered[rank - 1]) if rank <= n else math.inf


def screen(test, q):
    """Apply a prediction-only filter and summarize its empirical performance."""
    keep = test.gap <= q
    sizes = keep.groupby(test.test_id).sum()
    covered = scores(test) <= q
    skip = sizes == 1
    summary = {
        "coverage_test": float(covered.mean()),
        "share_tests_skipped": float(skip.mean()),
        "error_rate_among_skipped": float(1 - covered[skip].mean()) if skip.any() else None,
        "mean_set_size": float(sizes.mean()),
        "mean_K": len(test) / len(sizes),
        "share_arms_pruned": float(1 - sizes.sum() / len(test)),
    }
    if "year" in test:
        years = test.groupby("test_id").year.first()
        summary["coverage_by_year"] = covered.groupby(years).mean().to_dict()
    return keep, summary


def simulate(d, gamma, mode, mask_col=None, seed=0, reps=3):
    """Average clicks/gamma by test. Track traffic off the first measured maximizer.

    Group experiments by their original arm count K to simulate each group
    in parallel. A single surviving headline still receives gamma*K impressions.
    """
    if mode not in ("oracle", "ucb", "lola") or gamma <= 0 or reps <= 0 or d.empty:
        raise ValueError("Supply a valid policy, positive budget and non-empty tests")
    clicks = off_best = total = 0.0
    sizes = d.groupby("test_id").test_id.transform("size")
    for k, group in d.groupby(sizes):
        group = group.sort_values(["test_id", "idx"])
        ctr = group.ctr.to_numpy().reshape(-1, k)
        prior = group.pred.clip(lower=1e-4).to_numpy().reshape(-1, k)
        allow = np.ones_like(ctr, dtype=bool)
        if mask_col is not None:
            allow = group[mask_col].to_numpy(dtype=bool).reshape(-1, k)
            if not allow.any(axis=1).all():
                raise ValueError("Screening left an empty experiment")
        m, horizon = len(ctr), gamma * k
        rows = np.arange(m)
        best = ctr.argmax(1)
        for r in range(reps):
            rng = np.random.default_rng(seed + 7919 * r + k)
            pulls = np.zeros_like(ctr, dtype=float)
            wins = np.zeros_like(pulls)
            if mode == "oracle":
                pulls[rows, best] = horizon
                wins[rows, best] = rng.binomial(horizon, ctr[rows, best])
            else:
                alpha = UCB_ALPHA if mode == "ucb" else LOLA_ALPHA
                for t in range(1, horizon + 1):
                    lt = np.log(t)
                    n = np.maximum(pulls, 1)
                    u = np.where(pulls == 0, np.inf, wins / n + alpha * np.sqrt(lt / n))
                    if mode == "lola":
                        u2 = (prior * NAUX + wins) / (pulls + NAUX)
                        u2 += alpha * np.sqrt(lt / (pulls + NAUX))
                        u = np.minimum(u, u2)
                    u = np.where(allow, u, -np.inf)
                    # Preserve the pilot's seeded tie breaking for finite bounds.
                    chosen = (u + 1e-12 * rng.random((m, k))).argmax(1)
                    pulls[rows, chosen] += 1
                    wins[rows, chosen] += rng.random(m) < ctr[rows, chosen]
            clicks += wins.sum() / gamma / reps
            off_best += (pulls.sum() - pulls[rows, best].sum()) / reps
            total += pulls.sum() / reps
    return clicks / d.test_id.nunique(), off_best / total


def describe_demo(test):
    print("Synthetic tests     Predicted CTRs A/B/C   Kept    Measured winner")
    for name, arms in test.groupby("test_id"):
        kept = "".join("ABC"[i] for i in arms.loc[arms.keep, "idx"])
        winner = "ABC"[arms.loc[arms.is_best, "idx"].iloc[0]]
        rates = " ".join(f"{p:.1%}" for p in arms.pred)
        print(f"{name:20}{rates:23}{kept:8}{winner}")


def evaluate(d, reps=3, alphas=ALPHAS, gammas=GAMMAS, demo=False):
    val, test = prepare(d)
    cal = scores(val)
    result = {"n_val": len(cal), "n_test": test.test_id.nunique(), "q": {}, "gate": {}, "sim": {}}
    print(f"Calibration tests {len(cal)}   Evaluation tests {result['n_test']}")
    policies = [("oracle", "oracle", None), ("UCB", "ucb", None), ("LOLA", "lola", None)]
    for a in alphas:
        q = threshold(cal, a)
        col = f"in_C_{a}"
        test[col], stats = screen(test, q)
        # JSON has no infinity. A null threshold represents an all-arm set.
        result["q"][a] = q if math.isfinite(q) else None
        result["gate"][a] = stats
        print(
            f"alpha {a:g}   q {q:.5f}   coverage {stats['coverage_test']:.2%}   "
            f"pruned {stats['share_arms_pruned']:.2%}   singletons {stats['share_tests_skipped']:.2%}"
        )
        if demo:
            describe_demo(test.assign(keep=test[col]))
    for mode in ("lola", "ucb"):
        for a in alphas:
            policies.append((f"Gate-{mode.upper()} a={a}", mode, f"in_C_{a}"))
    for g in gammas:
        print(
            f"\nBudget gamma {g}   Replicates {reps}\nPolicy               Clicks/gamma    Traffic off best",
            flush=True,
        )
        result["sim"][g] = {}
        for name, mode, col in policies:
            c, off = simulate(test, g, mode, col, seed=g, reps=reps)
            result["sim"][g][name] = {"clicks_per_period": c, "share_traffic_off_best": off}
            print(f"{name:21}{c:12.5f}{off:19.2%}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reps", type=int, nargs="?", default=3)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="Run four synthetic examples in memory")
    group.add_argument(
        "--sets-only",
        action="store_true",
        help="Check held-out sets without simulation or file writes",
    )
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error("reps must be positive")
    if args.demo:
        print(
            "Synthetic example only. The last two tests have identical forecasts and different winners."
        )
        evaluate(demo_inputs(), reps=args.reps, alphas=(0.10,), gammas=(100,), demo=True)
        return
    d = read_inputs(args.data_dir)
    result = evaluate(d, reps=args.reps, gammas=() if args.sets_only else GAMMAS)
    if not args.sets_only:
        out = args.data_dir / "conformal_gate.json"
        out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
