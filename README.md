# unmaskset

Parallel unmasking for diffusion language models scheduled as set selection under an explicit joint-error budget, instead of a per-token confidence threshold.

## Problem

A masked diffusion language model can write any subset of positions at once. One forward pass returns a marginal distribution for every masked position, and the decoder chooses how many of them to commit before spending the next pass. Committing one position per pass is exact but costs one pass per token, which is the thing diffusion decoding was supposed to avoid. Committing more is where the speedup lives, and where the damage happens: a set unmasked in parallel is drawn from the product of its marginals, not from their joint.

The standard training-free rule is a confidence threshold (Fast-dLLM, [arXiv 2505.22618](https://arxiv.org/abs/2505.22618)): unmask every position whose top probability clears tau. That test looks at one position at a time. It has no opinion about how many independent commitments the step is making, and no opinion about whether the positions it picked interact. The exact cost of committing a set S in parallel is its total correlation

    TC(S) = sum_i H(x_i) - H(x_S)

which is a property of the set, not of its members. So a threshold prices the wrong thing twice over. A step that happens to offer thirty eligible positions commits thirty gambles at once while the next step commits two, and the positions a confidence test likes best are often precisely the ones that are jointly constrained: a multi-token name is individually predictable at every position and jointly allows only a few combinations.

## What this does

`unmaskset` is a measurement harness plus a scheduler.

The harness is a reference language model whose joint distribution is known in closed form: a chain-structured Markov random field with bursty coupling, so the sequence has hard regions (runs of positions that have to be decided together) separated by easy filler. Everything a diffusion model gets from a forward pass, the per-position marginals conditioned on what has already been committed, is available exactly here by forward-backward, and so are the quantities the decoder does not get to see: the exact entropy, the exact pairwise mutual information, the exact likelihood of anything generated. That makes the distortion caused by parallel unmasking measurable rather than estimated. Decoding one position per pass is exact ancestral sampling, so the model's entropy is the achievable floor and everything above it is the price of the parallel approximation.

The scheduler, `CutBudget`, runs in two phases, both driven by quantities that come free with the forward pass that was happening anyway.

Phase one is exact. Committed positions cut the sequence: two masked positions with a committed position between them are conditionally independent, so their total correlation is zero and they can be written in the same pass at no cost at all. One position per masked run is therefore always free. The position taken is the one closest to the middle of its run, which splits that run in half and doubles the number of independent components available to the next pass. Repeated, that reaches a full sequence in a logarithmic number of passes with zero distortion.

Phase two is paid. Adding a second position to a run that already has one raises the bound on total correlation by at most that position's marginal entropy, so the remaining positions are admitted lowest entropy first while the running total stays inside a budget stated in nats. Budget zero is an exact parallel decoder; raising it buys passes at a rate the caller controls.

## Why it is interesting

The useful signal turned out not to be the one everybody thresholds on. Confidence measures whether a token is individually decided; what parallel unmasking needs to know is whether two tokens are decided together, and those come apart. In the reference model the correlation between a position's entropy and whether it sits on a strongly coupled edge is weakly negative: coupled positions look more confident, not less, which is exactly why a confidence rule walks into them.

What replaces it is structural and costs nothing to compute. The residual dependency graph is observable from the mask alone, and committing tokens is what cuts it, so the schedule should be chosen to cut it fast. That reframes the knob from "how sure am I about this token" to "how much joint error is this step allowed to spend", which is the quantity that actually adds up over a decode.

The repo also carries a negative result it would have been easy not to publish. Marginal drift, how much the still-masked marginals move when a set is committed, is a free online measurement of coupling strength, and an obvious thing to learn from. It does not help: an arm that builds an online coupling map from drift traces the same frontier as an arm that uses a flat constant (`ablations` in `docs/metrics.json`). Measurements land on edges that the commit just cut, and by the time a hard region has been measured it has mostly been decided. The structure was worth more than the estimate.

## Architecture

FigJam board: https://www.figma.com/board/N1YkNoEW8Lc1pQK8ILYiVI

The diagram shows one decode step end to end: a forward pass produces per-position marginals, a selection rule turns those into a set, the set is committed by sampling each member from its own marginal, and the loop repeats until nothing is masked, after which the finished sequence is scored against the reference model to produce the frontier.

```mermaid
graph TD
  A["forward pass gives every masked position a marginal"] --> B["phase one: one position per masked run, taken at its middle"]
  B --> C["cost zero: separate runs are conditionally independent"]
  C --> D["phase two: admit lowest entropy positions while summed entropy stays under the budget"]
  D --> E["commit the set, sampling each member from its own marginal"]
  E --> F["runs split in two, next pass has twice as many independent components"]
  F --> A
```

## Results

![Before vs After](docs/before_after.png)

The metric is excess negative log likelihood: the mean negative log probability, under the reference model, of the sequences a decoder generates, minus that model's exact entropy. Zero means the decoder's output distribution is indistinguishable from the reference model's own; higher means the parallel factorization has bent it. The x axis is model forward passes per sequence, which is what parallel unmasking is trying to buy. All arms decode the same 6000 reference instances of length 24 with the same sampling seed, so the comparison is paired.

The baseline is the confidence threshold rule, swept over tau. To hold output within 0.01 nats per token of the reference model it needs **20.78 forward passes** out of a sequential 24, a 1.16x saving. The two-phase budget rule holds the same quality at **4.93 passes**, a 4.2x reduction against the baseline and 4.9x against sequential decoding. Read the other way, at a matched budget of five passes the confidence rule sits at 0.215 nats per token of distortion and the two-phase rule at -0.0002 plus or minus 0.0022, which is exact within sampling error, as the theory says it should be: at budget zero the rule provably only unmasks mutually independent positions.

The gap is not about tuning. Fixed k per step and the marginals-only entropy budget both land near 20 passes at the same quality target, because neither can tell an easy region from a hard one and both must therefore be conservative everywhere. The oracle arm, which reads exact pairwise mutual information off the reference model and is not a deployable decoder, gets to 3.85 passes. The free rule closes 94 percent of the distance from the confidence baseline to that bound.

One caveat stated plainly: the reference model is first order Markov, so a single committed token cuts the dependency graph exactly, and phase one is exactly free. In a real bidirectional model separation is approximate rather than exact and phase one would leak a little. That is what the phase two budget is for, and quantifying the leak on a real diffusion LM is the obvious next step.

## Install and run

```
pip install -r requirements.txt
python examples/demo.py          # runs every arm, writes docs/metrics.json
python examples/make_chart.py    # renders docs/before_after.png from that file
python -m pytest tests -q        # 21 tests, exactness checked against enumeration
```

The demo takes about four minutes on a laptop CPU and needs only numpy. Nothing is downloaded and no GPU is used.

Using the scheduler on its own:

```python
import numpy as np
from unmaskset import CutBudget, decode, random_chain

model, _ = random_chain(np.random.default_rng(0), batch=64, length=24, vocab=6)
values, passes = decode(model, CutBudget(budget=0.0), np.random.default_rng(1))

print(passes.mean())                                   # 5.0 forward passes
print((model.nll(values) - model.entropy()).mean())    # about 0, decode is exact
```

`CutBudget(budget)` is the scheduler. `ConfidenceThreshold(tau)`, `FixedK(k)`, `EntropyBudget(nats)`, `Sequential()` and `OracleCoupling(nats)` are the comparison arms, all with the same call signature, so a new rule is one class.

## Example output

From `python examples/demo.py`:

```
reference model: 6000 instances, length 24, vocab 6
  entropy 0.8078 nats/token, total correlation 0.1092 nats/token
  hard edges 34.7 percent, mutual information hard 0.313 vs easy 0.008 nats
frontiers
  sequential       passes= 24.00  excess=-0.0015 +/- 0.0022
  confidence       knob=    0.95  passes= 22.67  excess=+0.0030 +/- 0.0023
  confidence       knob=     0.8  passes= 17.61  excess=+0.0351 +/- 0.0026
  confidence       knob=     0.6  passes= 10.47  excess=+0.1211 +/- 0.0033
  confidence       knob=     0.4  passes=  3.19  excess=+0.2516 +/- 0.0041
  cut-budget       knob=       0  passes=  5.00  excess=-0.0002 +/- 0.0022
  cut-budget       knob=     0.8  passes=  4.78  excess=+0.0231 +/- 0.0025
  cut-budget       knob=     1.5  passes=  4.25  excess=+0.0490 +/- 0.0026
  cut-budget       knob=       3  passes=  3.52  excess=+0.0971 +/- 0.0030
  oracle-coupling  knob=    0.03  passes=  4.73  excess=-0.0013 +/- 0.0032

forward passes to stay within 0.01 nats/token of the reference model
  confidence       20.78
  fixed-k          20.36
  entropy-budget   19.21
  cut-budget        4.93
  oracle-coupling   3.85

exact parallel decode (budget 0): 5.00 passes, excess -0.0002 +/- 0.0022 nats/token
```

Ablations, also written to `docs/metrics.json`:

| Ablation | Result | Note |
|---|---|---|
| Phase one takes the middle of each run | 5.00 passes, exact | splits runs evenly, doubles components per pass |
| Phase one takes the lowest entropy position | 9.39 passes, exact | same exactness, 1.9x more passes |
| Coupling learned online from marginal drift | 4.64 passes at 0.081 excess | learning the coupling map buys nothing |
| Coupling held at a flat constant | 5.03 passes at 0.065 excess | the structure carries the win, not the estimate |
