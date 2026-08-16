"""Measure the forward pass versus distortion frontier of parallel unmasking.

Every arm decodes the same batch of reference models with the same sampling
seed, so the comparison is paired. The reported distortion is the mean negative
log likelihood of the generated sequences under the reference model, minus that
model's exact entropy. Committing one position per forward pass is exact
ancestral sampling, so the entropy is the achievable floor and the difference is
the price of replacing the joint by a product of marginals.

Writes docs/metrics.json and prints the table that the README quotes.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unmaskset.chain import ChainModel, random_chain
from unmaskset.decode import decode
from unmaskset.selectors import (
    ConfidenceThreshold,
    CutBudget,
    DriftMap,
    EntropyBudget,
    FixedK,
    OracleCoupling,
    Sequential,
)

CONFIG = dict(
    length=24,
    vocab=6,
    batch=6000,
    oracle_batch=3000,
    ablation_batch=1500,
    unary_scale=2.0,
    easy=0.25,
    hard=3.5,
    p_enter=0.12,
    p_stay=0.78,
    model_seed=0,
    decode_seed=1,
)
QUALITY_TARGET = 0.01  # nats per token above the reference model entropy


def evaluate(model, entropy, selector, seed, length):
    values, passes = decode(model, selector, np.random.default_rng(seed))
    excess = (model.nll(values) - entropy) / length
    return dict(
        knob=float(selector.knob),
        passes=float(passes.mean()),
        excess=float(excess.mean()),
        stderr=float(excess.std(ddof=1) / np.sqrt(len(excess))),
    )


def sweep(model, entropy, selectors, seed, length, label):
    rows = []
    start = time.time()
    for selector in selectors:
        row = evaluate(model, entropy, selector, seed, length)
        rows.append(row)
        print(
            f"  {label:16s} knob={row['knob']:>8.3g}  passes={row['passes']:6.2f}  "
            f"excess={row['excess']:+.4f} +/- {row['stderr']:.4f}",
            flush=True,
        )
    rows.sort(key=lambda r: r["passes"])
    print(f"  [{label} {time.time() - start:.1f}s]", flush=True)
    return rows


def interpolate(rows, key_in, key_out, target):
    """Linear interpolation along a monotone-ish frontier, None if out of range."""
    pts = sorted(((r[key_in], r[key_out]) for r in rows), key=lambda p: p[0])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if target < min(xs) or target > max(xs):
        return None
    for i in range(len(xs) - 1):
        if xs[i] <= target <= xs[i + 1]:
            if xs[i + 1] == xs[i]:
                return float(ys[i])
            frac = (target - xs[i]) / (xs[i + 1] - xs[i])
            return float(ys[i] + frac * (ys[i + 1] - ys[i]))
    return None


def main():
    cfg = CONFIG
    length, vocab = cfg["length"], cfg["vocab"]
    rng = np.random.default_rng(cfg["model_seed"])
    model, is_hard = random_chain(
        rng,
        cfg["batch"],
        length,
        vocab,
        unary_scale=cfg["unary_scale"],
        easy=cfg["easy"],
        hard=cfg["hard"],
        p_enter=cfg["p_enter"],
        p_stay=cfg["p_stay"],
    )
    entropy = model.entropy()
    mi = model.adjacent_mutual_information()
    print(
        f"reference model: {cfg['batch']} instances, length {length}, vocab {vocab}\n"
        f"  entropy {entropy.mean() / length:.4f} nats/token, "
        f"total correlation {mi.sum(axis=1).mean() / length:.4f} nats/token\n"
        f"  hard edges {is_hard.mean() * 100:.1f} percent, "
        f"mutual information hard {mi[is_hard].mean():.3f} vs "
        f"easy {mi[~is_hard].mean():.3f} nats",
        flush=True,
    )

    seed = cfg["decode_seed"]
    results = {}
    print("frontiers", flush=True)
    ref = evaluate(model, entropy, Sequential(), seed, length)
    print(
        f"  {'sequential':16s} passes={ref['passes']:6.2f}  "
        f"excess={ref['excess']:+.4f} +/- {ref['stderr']:.4f}",
        flush=True,
    )
    results["sequential"] = [ref]

    results["fixed-k"] = sweep(
        model,
        entropy,
        [FixedK(k) for k in (1, 2, 3, 4, 6, 8, 12, 24)],
        seed,
        length,
        "fixed-k",
    )
    results["confidence"] = sweep(
        model,
        entropy,
        [
            ConfidenceThreshold(t)
            for t in (0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.0)
        ],
        seed,
        length,
        "confidence",
    )
    results["entropy-budget"] = sweep(
        model,
        entropy,
        [EntropyBudget(b) for b in (0.2, 0.5, 1.0, 2.0, 4.0, 7.0, 12.0, 1e9)],
        seed,
        length,
        "entropy-budget",
    )
    results["cut-budget"] = sweep(
        model,
        entropy,
        [CutBudget(b) for b in (0.0, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 1e9)],
        seed,
        length,
        "cut-budget",
    )

    n_or = cfg["oracle_batch"]
    oracle_model = ChainModel(model.unary[:n_or], model.pair[:n_or])
    results["oracle-coupling"] = sweep(
        oracle_model,
        entropy[:n_or],
        [OracleCoupling(b) for b in (0.01, 0.03, 0.08, 0.2, 0.5, 1.2)],
        seed,
        length,
        "oracle-coupling",
    )

    print("ablations", flush=True)
    n_ab = cfg["ablation_batch"]
    ab_model = ChainModel(model.unary[:n_ab], model.pair[:n_ab])
    ab_entropy = entropy[:n_ab]
    ablations = {}
    ablations["phase-one-entropy"] = sweep(
        ab_model,
        ab_entropy,
        [CutBudget(b, phase_one="entropy") for b in (0.0, 0.8, 1.5, 3.0, 6.0)],
        seed,
        length,
        "phase-one-entropy",
    )
    ablations["phase-one-middle"] = sweep(
        ab_model,
        ab_entropy,
        [CutBudget(b, phase_one="middle") for b in (0.0, 0.8, 1.5, 3.0, 6.0)],
        seed,
        length,
        "phase-one-middle",
    )
    ablations["drift-map-learned"] = sweep(
        ab_model,
        ab_entropy,
        [DriftMap(b, prior_weight=1.0) for b in (0.03, 0.15, 0.25, 0.4, 0.7)],
        seed,
        length,
        "drift-learned",
    )
    ablations["drift-map-static"] = sweep(
        ab_model,
        ab_entropy,
        [DriftMap(b, prior_weight=1e12) for b in (0.03, 0.15, 0.25, 0.4, 0.7)],
        seed,
        length,
        "drift-static",
    )

    headline = {}
    for name, rows in results.items():
        if name == "sequential":
            continue
        headline[name] = dict(
            passes_at_quality=interpolate(rows, "excess", "passes", QUALITY_TARGET),
            excess_at_five_passes=interpolate(rows, "passes", "excess", 5.0),
        )
    exact = [r for r in results["cut-budget"] if r["knob"] == 0.0][0]

    payload = dict(
        config=cfg,
        quality_target=QUALITY_TARGET,
        reference=dict(
            entropy_per_token=float(entropy.mean() / length),
            total_correlation_per_token=float(mi.sum(axis=1).mean() / length),
            hard_edge_fraction=float(is_hard.mean()),
            mi_hard=float(mi[is_hard].mean()),
            mi_easy=float(mi[~is_hard].mean()),
            sequential_passes=ref["passes"],
            sequential_excess=ref["excess"],
            sequential_stderr=ref["stderr"],
        ),
        frontiers=results,
        ablations=ablations,
        headline=headline,
        exact_point=exact,
    )
    docs = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs"
    )
    os.makedirs(docs, exist_ok=True)
    with open(os.path.join(docs, "metrics.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    print("\nforward passes to stay within "
          f"{QUALITY_TARGET} nats/token of the reference model", flush=True)
    for name in ("confidence", "fixed-k", "entropy-budget", "cut-budget",
                 "oracle-coupling"):
        value = headline[name]["passes_at_quality"]
        shown = f"{value:.2f}" if value is not None else "not reached"
        print(f"  {name:16s} {shown}", flush=True)
    print(
        f"\nexact parallel decode (budget 0): {exact['passes']:.2f} passes, "
        f"excess {exact['excess']:+.4f} +/- {exact['stderr']:.4f} nats/token",
        flush=True,
    )
    print("wrote docs/metrics.json", flush=True)


if __name__ == "__main__":
    main()
