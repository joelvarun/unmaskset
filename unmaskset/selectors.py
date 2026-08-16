"""Rules that pick which masked positions get unmasked together in one step.

A diffusion decoding step gives one marginal distribution per masked position.
Unmasking a set S in parallel draws every member independently from its own
marginal, so the step samples from the product of marginals rather than from the
true joint. The exact cost of that substitution is the total correlation

    TC(S) = sum_{i in S} H(x_i) - H(x_S)

which is zero only if the members of S are mutually independent given what has
already been unmasked. Two facts follow, and the selectors below are organised
around them.

First, the error of a step is a property of the whole set, not of its members.
A per-token confidence test says nothing about how many independent commitments
a step is making, so a step that happens to offer thirty eligible positions
commits thirty gambles at once while the next step commits two.

Second, total correlation obeys the marginals-only bound

    TC(S) <= sum_{i in S} H(x_i) - max_{i in S} H(x_i)

whose every term comes free with the forward pass. That bound is safe but it
charges full price for positions that are actually independent, so it cannot
distinguish an easy region from a hard one. Closing that gap needs coupling
information, which DriftMap estimates online at no extra cost and
OracleCoupling reads exactly from the reference model.
"""

import bisect

import numpy as np

INF = np.inf


def position_entropy(probs):
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(probs > 0, probs * np.log(probs), 0.0)
    return -term.sum(axis=-1)


def total_variation(p, q):
    return 0.5 * np.abs(p - q).sum(axis=-1)


def _prefix_budget(cost, revealed, budget):
    """Largest prefix of positions ordered by ascending cost that fits the budget.

    Positions are sorted by cost; the bound for the first m of them is
    sum(cost[:m]) - cost[m-1], which is zero at m = 1 and non decreasing in m,
    so at least one position is always selected and the feasible set is a prefix.
    """
    masked_cost = np.where(revealed, INF, cost)
    order = np.argsort(masked_cost, axis=1, kind="stable")
    sorted_cost = np.take_along_axis(masked_cost, order, axis=1)
    valid = np.isfinite(sorted_cost)
    finite_cost = np.where(valid, sorted_cost, 0.0)
    cum = np.cumsum(finite_cost, axis=1)
    bound = np.where(valid, cum - finite_cost, INF)
    ok = valid & (bound <= budget)
    keep = np.cumprod(ok, axis=1).astype(bool)
    selected = np.zeros_like(revealed)
    np.put_along_axis(selected, order, keep, axis=1)
    return selected


def _force_progress(selected, revealed, cost, active):
    """Guarantee every unfinished instance unmasks at least one position."""
    empty = active & ~selected.any(axis=1)
    if empty.any():
        pick = np.argmin(np.where(revealed, INF, cost), axis=1)
        rows = np.nonzero(empty)[0]
        selected[rows, pick[rows]] = True
    return selected


def _path_min_table(coupling):
    """table[b, a, c] = smallest edge coupling on the path from a to c, a < c.

    A selected set on a chain is itself a Markov chain, so its total correlation
    is the sum of mutual information between consecutive selected positions, and
    the data processing inequality bounds each of those terms by the smallest
    adjacent coupling on the path between them. An already unmasked position on
    the path cuts the chain, which shows up here as a zero edge.
    """
    batch, edges = coupling.shape
    length = edges + 1
    table = np.full((batch, length, length), INF)
    for c in range(1, length):
        np.minimum(table[:, :, c - 1], coupling[:, c - 1][:, None], out=table[:, :, c])
        table[:, c, c] = INF
    return table


def _coupling_greedy(order, revealed, active, table, budget):
    """Add positions cheapest first while the bounded total correlation fits."""
    batch, length = revealed.shape
    selected = np.zeros_like(revealed)
    for b in range(batch):
        if not active[b]:
            continue
        chosen = []
        cost = 0.0
        row = table[b]
        for pos in order[b]:
            pos = int(pos)
            if revealed[b, pos]:
                break
            idx = bisect.bisect_left(chosen, pos)
            delta = 0.0
            left = chosen[idx - 1] if idx > 0 else None
            right = chosen[idx] if idx < len(chosen) else None
            if left is not None:
                delta += row[left, pos]
            if right is not None:
                delta += row[pos, right]
            if left is not None and right is not None:
                delta -= row[left, right]
            if not chosen or cost + delta <= budget:
                chosen.insert(idx, pos)
                cost += delta
        selected[b, chosen] = True
    return selected


class Selector:
    name = "selector"
    knob = 0.0

    def reset(self):
        pass

    def __call__(self, probs, revealed, active, model, values):
        raise NotImplementedError


class Sequential(Selector):
    """One position per step, lowest entropy first. Exact ancestral sampling."""

    name = "sequential"

    def __call__(self, probs, revealed, active, model, values):
        ent = position_entropy(probs)
        selected = np.zeros_like(revealed)
        return _force_progress(selected, revealed, ent, active)


class FixedK(Selector):
    """Unmask a constant number of positions per step, lowest entropy first.

    A blunt but honest set-size control: the number of simultaneous commitments
    is capped even though nothing is known about which of them interact.
    """

    name = "fixed-k"

    def __init__(self, k):
        self.k = int(k)
        self.knob = self.k

    def __call__(self, probs, revealed, active, model, values):
        ent = np.where(revealed, INF, position_entropy(probs))
        order = np.argsort(ent, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(ent.shape[1])[None, :], axis=1)
        selected = (rank < self.k) & ~revealed
        return _force_progress(selected, revealed, ent, active)


class ConfidenceThreshold(Selector):
    """Confidence aware parallel decoding: unmask every position above a threshold.

    The standard training free rule (Fast-dLLM, arXiv 2505.22618). The test is
    applied to each position on its own, so the number of independent
    commitments made in a step is whatever the step happens to offer.
    """

    name = "confidence"

    def __init__(self, tau):
        self.tau = float(tau)
        self.knob = self.tau

    def __call__(self, probs, revealed, active, model, values):
        conf = probs.max(axis=-1)
        selected = (conf >= self.tau) & ~revealed
        ent = position_entropy(probs)
        return _force_progress(selected, revealed, ent, active)


class EntropyBudget(Selector):
    """Unmask the largest set whose total correlation upper bound fits a budget."""

    name = "entropy-budget"

    def __init__(self, budget):
        self.budget = float(budget)
        self.knob = self.budget

    def __call__(self, probs, revealed, active, model, values):
        ent = position_entropy(probs)
        selected = _prefix_budget(ent, revealed, self.budget)
        return _force_progress(selected, revealed, ent, active)


def segment_id(revealed):
    """Label each maximal run of still-masked positions, shape (B, L).

    Already committed positions cut the chain, so two masked positions with a
    committed position between them are conditionally independent. Runs are
    therefore the connected components of the residual dependency graph.
    """
    masked = ~revealed
    prev_revealed = np.pad(revealed[:, :-1], ((0, 0), (1, 0)), constant_values=True)
    ids = np.cumsum((masked & prev_revealed).astype(np.int64), axis=1)
    return np.where(masked, ids, -1)


def run_midpoints(revealed):
    """One position per masked run, as close to its middle as possible."""
    batch, length = revealed.shape
    idx = np.arange(length)[None, :]
    big = length * 4
    left = np.maximum.accumulate(np.where(revealed, idx, -big), axis=1)
    right = np.minimum.accumulate(
        np.where(revealed, idx, big)[:, ::-1], axis=1
    )[:, ::-1]
    left = np.where(left < 0, -1, left)
    right = np.where(right >= length, length, right)
    balance = np.abs((idx - left) - (right - idx)).astype(float)
    return np.where(revealed, INF, balance)


class CutBudget(Selector):
    """Set selection on the residual dependency graph under an error budget.

    Two phases, both driven by quantities that come free with the forward pass
    that is happening anyway.

    Phase one is exact. Positions in different masked runs are separated by an
    already committed position, so they are conditionally independent and their
    total correlation is zero: one position per run can always be unmasked in
    parallel at no cost at all. The position taken is the one closest to the
    middle of its run, which splits that run into two balanced runs and doubles
    the number of independent components available to the next step.

    Phase two is paid. Adding a second position to a run that already has one
    raises the bound on total correlation by at most that position's marginal
    entropy, so remaining positions are admitted lowest entropy first while the
    running total stays inside an explicit budget in nats. Budget zero is a
    fully exact parallel decoder; raising it trades distortion for passes on a
    frontier the caller controls.
    """

    name = "cut-budget"

    def __init__(self, budget, phase_one="middle"):
        self.budget = float(budget)
        self.knob = self.budget
        self.phase_one = phase_one

    def __call__(self, probs, revealed, active, model, values):
        ent = position_entropy(probs)
        if self.phase_one == "middle":
            key = run_midpoints(revealed)
        else:
            key = np.where(revealed, INF, ent)
        seg = segment_id(revealed)
        order = np.argsort(key, axis=1, kind="stable")
        seg_sorted = np.take_along_axis(seg, order, axis=1)
        first = np.zeros_like(revealed)
        seen = np.zeros((revealed.shape[0], revealed.shape[1] + 2), dtype=bool)
        rows = np.arange(revealed.shape[0])
        for rank in range(revealed.shape[1]):
            pos = order[:, rank]
            sid = seg_sorted[:, rank]
            take = (sid >= 0) & ~seen[rows, sid]
            first[rows[take], pos[take]] = True
            seen[rows[take], sid[take]] = True
        first &= ~revealed

        paid_cost = np.where(revealed | first, INF, ent)
        paid = _prefix_budget_cumulative(paid_cost, self.budget)
        selected = first | paid
        return _force_progress(selected, revealed, ent, active)


def _prefix_budget_cumulative(cost, budget):
    """Admit ascending-cost positions while the cumulative cost fits the budget."""
    order = np.argsort(cost, axis=1, kind="stable")
    sorted_cost = np.take_along_axis(cost, order, axis=1)
    valid = np.isfinite(sorted_cost)
    cum = np.cumsum(np.where(valid, sorted_cost, 0.0), axis=1)
    ok = valid & (cum <= budget)
    keep = np.cumprod(ok, axis=1).astype(bool)
    selected = np.zeros(cost.shape, dtype=bool)
    np.put_along_axis(selected, order, keep, axis=1)
    return selected


class DriftMap(Selector):
    """Budget the coupling, estimated online from free marginal drift.

    Committing a token moves the marginals of every position that depended on
    it. That movement is measured, not predicted, and it costs nothing: it is
    the total variation between this step's marginals and the last step's. Each
    measurement lands on an edge that is now cut and therefore no longer matters
    on its own, but coupling is bursty, so a measurement is evidence about the
    edges around it. The estimate for an edge is a distance-weighted average of
    the measurements taken nearby, shrunk towards a prior while the map is still
    empty. Selection then runs the same bounded greedy as the oracle arm, on the
    estimated coupling instead of the true one.
    """

    name = "drift-map"

    def __init__(self, budget, smooth=2.0, prior=0.20, prior_weight=1.0):
        self.budget = float(budget)
        self.knob = self.budget
        self.smooth = float(smooth)
        self.prior = float(prior)
        self.prior_weight = float(prior_weight)
        self.reset()

    def reset(self):
        self.prev_probs = None
        self.prev_revealed = None
        self.obs = None
        self.seen = None
        self.kernel = None

    def _update(self, probs, revealed):
        if self.prev_probs is None:
            batch, length = revealed.shape
            self.obs = np.zeros((batch, length - 1))
            self.seen = np.zeros((batch, length - 1))
            e = np.arange(length - 1)
            self.kernel = np.exp(-np.abs(e[:, None] - e[None, :]) / self.smooth)
            return
        drift = total_variation(probs, self.prev_probs)
        fresh = revealed & ~self.prev_revealed
        masked = ~revealed
        left_edge = fresh[:, :-1] & masked[:, 1:]
        right_edge = fresh[:, 1:] & masked[:, :-1]
        share = np.zeros_like(drift)
        share[:, 1:] += left_edge
        share[:, :-1] += right_edge
        share = np.where(share > 0, share, 1.0)
        contrib = np.zeros_like(self.obs)
        contrib += left_edge * (drift[:, 1:] / share[:, 1:])
        contrib += right_edge * (drift[:, :-1] / share[:, :-1])
        hit = (left_edge | right_edge).astype(float)
        self.obs = np.where(hit > 0, contrib, self.obs)
        self.seen = np.maximum(self.seen, hit)

    def _estimate(self):
        num = (self.obs * self.seen) @ self.kernel
        den = self.seen @ self.kernel
        return (num + self.prior_weight * self.prior) / (den + self.prior_weight)

    def __call__(self, probs, revealed, active, model, values):
        self._update(probs, revealed)
        self.prev_probs = probs
        self.prev_revealed = revealed.copy()
        coupling = self._estimate()
        coupling = np.where(revealed[:, :-1] | revealed[:, 1:], 0.0, coupling)
        table = _path_min_table(coupling)
        ent = np.where(revealed, INF, position_entropy(probs))
        order = np.argsort(ent, axis=1, kind="stable")
        selected = _coupling_greedy(order, revealed, active, table, self.budget)
        return _force_progress(selected, revealed, ent, active)


class OracleCoupling(Selector):
    """Upper bound arm: the same greedy, run on exact mutual information.

    A real diffusion model cannot read pairwise mutual information off a single
    forward pass, so this is not a deployable rule. It measures how much of the
    forward-pass reduction is reachable at all if the coupling were known.
    """

    name = "oracle-coupling"

    def __init__(self, budget):
        self.budget = float(budget)
        self.knob = self.budget

    def __call__(self, probs, revealed, active, model, values):
        mi = model.adjacent_mutual_information(revealed, values)
        mi = np.where(revealed[:, :-1] | revealed[:, 1:], 0.0, mi)
        table = _path_min_table(mi)
        ent = np.where(revealed, INF, position_entropy(probs))
        order = np.argsort(ent, axis=1, kind="stable")
        selected = _coupling_greedy(order, revealed, active, table, self.budget)
        return _force_progress(selected, revealed, ent, active)
