import itertools
import sys

import numpy as np
import pytest

sys.path.insert(0, ".")

from unmaskset.chain import ChainModel, random_chain


def brute_force(model):
    """Enumerate every sequence and return probabilities, shape (B, V**L)."""
    seqs = np.array(list(itertools.product(range(model.vocab), repeat=model.length)))
    scores = np.zeros((model.batch, len(seqs)))
    for s, seq in enumerate(seqs):
        val = model.unary[:, np.arange(model.length), seq].sum(axis=1)
        edge = np.arange(model.length - 1)
        val += model.pair[:, edge, seq[:-1], seq[1:]].sum(axis=1)
        scores[:, s] = val
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return seqs, probs


def small_model(seed=0):
    rng = np.random.default_rng(seed)
    model, _ = random_chain(rng, batch=3, length=4, vocab=3, hard=2.0, p_enter=0.5)
    return model


def test_marginals_match_enumeration():
    model = small_model()
    seqs, probs = brute_force(model)
    log_marg, _ = model.marginals()
    got = np.exp(log_marg)
    for i in range(model.length):
        for v in range(model.vocab):
            want = probs[:, seqs[:, i] == v].sum(axis=1)
            assert np.allclose(got[:, i, v], want, atol=1e-10)


def test_conditional_marginals_match_enumeration():
    model = small_model(seed=1)
    seqs, probs = brute_force(model)
    revealed = np.zeros((model.batch, model.length), dtype=bool)
    revealed[:, 1] = True
    values = np.zeros((model.batch, model.length), dtype=np.int64)
    values[:, 1] = 2
    log_marg, _ = model.marginals(revealed, values)
    got = np.exp(log_marg)
    keep = seqs[:, 1] == 2
    cond = probs[:, keep] / probs[:, keep].sum(axis=1, keepdims=True)
    sub = seqs[keep]
    for i in range(model.length):
        for v in range(model.vocab):
            want = cond[:, sub[:, i] == v].sum(axis=1)
            assert np.allclose(got[:, i, v], want, atol=1e-10)


def test_entropy_matches_enumeration():
    model = small_model(seed=2)
    _, probs = brute_force(model)
    want = -(probs * np.log(probs)).sum(axis=1)
    assert np.allclose(model.entropy(), want, atol=1e-9)


def test_nll_matches_enumeration():
    model = small_model(seed=3)
    seqs, probs = brute_force(model)
    rng = np.random.default_rng(7)
    pick = rng.integers(0, len(seqs), size=model.batch)
    values = seqs[pick]
    want = -np.log(probs[np.arange(model.batch), pick])
    assert np.allclose(model.nll(values), want, atol=1e-9)


def test_mutual_information_matches_enumeration():
    model = small_model(seed=4)
    seqs, probs = brute_force(model)
    mi = model.adjacent_mutual_information()
    for i in range(model.length - 1):
        joint = np.zeros((model.batch, model.vocab, model.vocab))
        for a in range(model.vocab):
            for b in range(model.vocab):
                sel = (seqs[:, i] == a) & (seqs[:, i + 1] == b)
                joint[:, a, b] = probs[:, sel].sum(axis=1)
        px = joint.sum(axis=2)
        py = joint.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log(joint / (px[:, :, None] * py[:, None, :]))
        want = np.where(joint > 0, joint * ratio, 0.0).sum(axis=(1, 2))
        assert np.allclose(mi[:, i], want, atol=1e-10)


def test_total_correlation_chain_rule():
    """For a Markov chain the total correlation is the sum of adjacent MI."""
    model = small_model(seed=5)
    log_marg, _ = model.marginals()
    node_entropy = -(np.exp(log_marg) * log_marg).sum(axis=-1).sum(axis=-1)
    tc = node_entropy - model.entropy()
    assert np.allclose(tc, model.adjacent_mutual_information().sum(axis=1), atol=1e-9)


@pytest.mark.parametrize("seed", [11, 12])
def test_clamped_positions_are_deterministic(seed):
    model = small_model(seed=seed)
    revealed = np.zeros((model.batch, model.length), dtype=bool)
    revealed[:, [0, 2]] = True
    values = np.array([[1, 0, 2, 0]] * model.batch)
    log_marg, _ = model.marginals(revealed, values)
    got = np.exp(log_marg)
    assert np.allclose(got[:, 0, 1], 1.0)
    assert np.allclose(got[:, 2, 2], 1.0)
