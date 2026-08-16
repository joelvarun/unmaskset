import itertools
import sys

import numpy as np

sys.path.insert(0, ".")

from unmaskset.chain import ChainModel, random_chain
from unmaskset.decode import decode
from unmaskset.selectors import (
    ConfidenceThreshold,
    CutBudget,
    EntropyBudget,
    FixedK,
    OracleCoupling,
    Sequential,
    position_entropy,
    run_midpoints,
    segment_id,
)

ALL = [
    Sequential(),
    FixedK(3),
    ConfidenceThreshold(0.6),
    EntropyBudget(1.5),
    CutBudget(0.0),
    CutBudget(2.0),
    OracleCoupling(0.1),
]


def make(batch=64, length=12, vocab=4, seed=0):
    rng = np.random.default_rng(seed)
    model, _ = random_chain(rng, batch, length, vocab)
    return model


def test_every_selector_finishes_and_fills_the_sequence():
    model = make()
    for selector in ALL:
        values, passes = decode(model, selector, np.random.default_rng(3))
        assert values.shape == (model.batch, model.length)
        assert values.min() >= 0 and values.max() < model.vocab
        assert (passes >= 1).all() and (passes <= model.length).all()


def test_sequential_uses_one_pass_per_position():
    model = make()
    _, passes = decode(model, Sequential(), np.random.default_rng(3))
    assert (passes == model.length).all()


def test_sequential_reproduces_the_reference_entropy():
    """One position per pass is exact ancestral sampling, so the mean negative
    log likelihood of what it generates is the reference model's entropy."""
    rng = np.random.default_rng(5)
    model, _ = random_chain(rng, batch=4000, length=8, vocab=4)
    entropy = model.entropy()
    values, _ = decode(model, Sequential(), np.random.default_rng(6))
    excess = model.nll(values) - entropy
    stderr = excess.std(ddof=1) / np.sqrt(len(excess))
    assert abs(excess.mean()) < 3.5 * stderr


def test_segment_labels_and_midpoints():
    revealed = np.array([[False, False, True, False, False, False, True, False]])
    assert segment_id(revealed).tolist() == [[1, 1, -1, 2, 2, 2, -1, 3]]
    mid = run_midpoints(revealed)
    assert np.isinf(mid[0, 2]) and np.isinf(mid[0, 6])
    assert int(np.argmin(mid[0, 3:6])) == 1  # middle of the three-wide run


def test_zero_budget_never_pairs_two_positions_from_one_run():
    """The exactness argument: positions in different runs are separated by an
    already committed position, so they are conditionally independent."""
    model = make(batch=256, length=16, seed=2)
    selector = CutBudget(0.0)
    rng = np.random.default_rng(7)
    revealed = np.zeros((model.batch, model.length), dtype=bool)
    values = np.zeros((model.batch, model.length), dtype=np.int64)
    while not revealed.all():
        log_marg, _ = model.marginals(revealed, values)
        probs = np.exp(log_marg)
        active = ~revealed.all(axis=1)
        selected = selector(probs, revealed, active, model, values) & ~revealed
        seg = segment_id(revealed)
        for b in range(model.batch):
            if not active[b]:
                continue
            ids = seg[b][selected[b]]
            assert len(ids) == len(set(ids.tolist()))
        draw = rng.random((model.batch, model.length, 1))
        sampled = (np.cumsum(probs, axis=-1) < draw).sum(axis=-1)
        values = np.where(selected, np.minimum(sampled, model.vocab - 1), values)
        revealed |= selected


def test_zero_budget_decode_is_exact():
    rng = np.random.default_rng(11)
    model, _ = random_chain(rng, batch=4000, length=8, vocab=4)
    entropy = model.entropy()
    values, passes = decode(model, CutBudget(0.0), np.random.default_rng(12))
    excess = model.nll(values) - entropy
    stderr = excess.std(ddof=1) / np.sqrt(len(excess))
    assert abs(excess.mean()) < 3.5 * stderr
    assert passes.mean() <= np.ceil(np.log2(model.length + 1))


def test_zero_budget_needs_only_logarithmically_many_passes():
    """Splitting each run at its middle doubles the number of runs per pass."""
    for length in (8, 16, 24, 32):
        model = make(batch=32, length=length, seed=length)
        _, passes = decode(model, CutBudget(0.0), np.random.default_rng(13))
        assert passes.max() <= int(np.ceil(np.log2(length + 1)))


def test_raising_the_budget_never_increases_passes():
    model = make(batch=256, length=20, seed=4)
    previous = None
    for budget in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        _, passes = decode(model, CutBudget(budget), np.random.default_rng(14))
        mean = passes.mean()
        if previous is not None:
            assert mean <= previous + 1e-9
        previous = mean


def test_entropy_budget_respects_the_total_correlation_bound():
    model = make(batch=128, length=14, seed=6)
    budget = 1.3
    selector = EntropyBudget(budget)
    revealed = np.zeros((model.batch, model.length), dtype=bool)
    values = np.zeros((model.batch, model.length), dtype=np.int64)
    log_marg, _ = model.marginals(revealed, values)
    probs = np.exp(log_marg)
    active = np.ones(model.batch, dtype=bool)
    selected = selector(probs, revealed, active, model, values)
    ent = position_entropy(probs)
    for b in range(model.batch):
        chosen = ent[b][selected[b]]
        if len(chosen) > 1:
            assert chosen.sum() - chosen.max() <= budget + 1e-9


def test_total_correlation_bound_holds_on_enumerated_joints():
    """sum of marginal entropies minus the largest one bounds total correlation."""
    rng = np.random.default_rng(9)
    model, _ = random_chain(rng, batch=6, length=5, vocab=3)
    seqs = np.array(list(itertools.product(range(3), repeat=5)))
    scores = np.zeros((6, len(seqs)))
    for s, seq in enumerate(seqs):
        val = model.unary[:, np.arange(5), seq].sum(axis=1)
        val += model.pair[:, np.arange(4), seq[:-1], seq[1:]].sum(axis=1)
        scores[:, s] = val
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    log_marg, _ = model.marginals()
    ent = position_entropy(np.exp(log_marg))
    for subset in ((0, 1), (0, 2), (1, 2, 3), (0, 1, 2, 3, 4)):
        keys = seqs[:, list(subset)]
        codes = np.zeros(len(seqs), dtype=np.int64)
        for col in range(keys.shape[1]):
            codes = codes * 3 + keys[:, col]
        joint = np.zeros((6, 3 ** len(subset)))
        np.add.at(joint.T, codes, probs.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            h_joint = -np.where(joint > 0, joint * np.log(joint), 0.0).sum(axis=1)
        marg = ent[:, list(subset)]
        tc = marg.sum(axis=1) - h_joint
        bound = marg.sum(axis=1) - marg.max(axis=1)
        assert (tc <= bound + 1e-9).all()
        assert (tc >= -1e-9).all()


def test_decoded_positions_are_only_written_once():
    model = make(batch=32, length=10, seed=8)
    for selector in ALL:
        rng = np.random.default_rng(15)
        revealed = np.zeros((model.batch, model.length), dtype=bool)
        values = np.zeros((model.batch, model.length), dtype=np.int64)
        while not revealed.all():
            log_marg, _ = model.marginals(revealed, values)
            probs = np.exp(log_marg)
            active = ~revealed.all(axis=1)
            selected = selector(probs, revealed, active, model, values)
            assert not (selected & revealed).any()
            draw = rng.random((model.batch, model.length, 1))
            sampled = (np.cumsum(probs, axis=-1) < draw).sum(axis=-1)
            values = np.where(
                selected & ~revealed, np.minimum(sampled, model.vocab - 1), values
            )
            revealed |= selected & ~revealed
        selector.reset()


def test_oracle_and_cut_budget_agree_on_a_fully_cut_state():
    """With every other position committed, both rules take the free set."""
    model = make(batch=16, length=9, seed=10)
    revealed = np.zeros((model.batch, model.length), dtype=bool)
    revealed[:, 1::2] = True
    values = np.zeros((model.batch, model.length), dtype=np.int64)
    log_marg, _ = model.marginals(revealed, values)
    probs = np.exp(log_marg)
    active = np.ones(model.batch, dtype=bool)
    a = CutBudget(0.0)(probs, revealed, active, model, values)
    b = OracleCoupling(0.0)(probs, revealed, active, model, values)
    assert (a == ~revealed).all()
    assert (b == ~revealed).all()


def test_chain_model_slicing_matches_original():
    model = make(batch=8, length=7, seed=12)
    sub = ChainModel(model.unary[:3], model.pair[:3])
    assert np.allclose(sub.entropy(), model.entropy()[:3])
