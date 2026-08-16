"""Exact chain-structured reference language model.

The reference distribution is a first-order Markov random field over token
positions. It plays the role of the "true" sequence distribution that a masked
diffusion language model is trying to sample from. Everything a diffusion
decoder gets from a forward pass (per-position marginals over the vocabulary,
conditioned on whatever has already been unmasked) is available here in closed
form via forward-backward, so the distortion introduced by parallel unmasking
can be measured exactly instead of estimated.

All operations are batched over an axis of independent problem instances.
"""

import numpy as np

NEG_INF = -1e30


def logsumexp(a, axis):
    """Numerically stable logsumexp that tolerates all-minus-infinity slices."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m) & (m > NEG_INF / 2), m, 0.0)
    with np.errstate(divide="ignore"):
        out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _entropy_from_log(logp, axis=-1):
    p = np.exp(logp)
    with np.errstate(invalid="ignore"):
        term = np.where(p > 0, p * logp, 0.0)
    return -np.sum(term, axis=axis)


class ChainModel:
    """Batched first-order MRF over sequences of length L with vocabulary V.

    log p(x) = sum_i unary[i, x_i] + sum_i pair[i, x_i, x_{i+1}] - log Z
    """

    def __init__(self, unary, pair):
        self.unary = np.asarray(unary, dtype=np.float64)
        self.pair = np.asarray(pair, dtype=np.float64)
        self.batch, self.length, self.vocab = self.unary.shape
        assert self.pair.shape == (self.batch, self.length - 1, self.vocab, self.vocab)

    def _clamped_unary(self, revealed, values):
        """Unary potentials with already-unmasked positions pinned to their value."""
        u = self.unary.copy()
        if revealed is None:
            return u
        onehot = np.eye(self.vocab)[values]
        clamp = np.where(onehot > 0, 0.0, NEG_INF)
        return np.where(revealed[:, :, None], u + clamp, u)

    def _messages(self, revealed=None, values=None):
        u = self._clamped_unary(revealed, values)
        B, L, V = self.batch, self.length, self.vocab
        alpha = np.empty((L, B, V))
        beta = np.empty((L, B, V))
        alpha[0] = u[:, 0, :]
        for i in range(1, L):
            alpha[i] = u[:, i, :] + logsumexp(
                alpha[i - 1][:, :, None] + self.pair[:, i - 1], axis=1
            )
        beta[L - 1] = 0.0
        for i in range(L - 2, -1, -1):
            beta[i] = logsumexp(
                self.pair[:, i] + (u[:, i + 1, :] + beta[i + 1])[:, None, :], axis=2
            )
        log_z = logsumexp(alpha[L - 1] + beta[L - 1], axis=1)
        return u, alpha, beta, log_z

    def marginals(self, revealed=None, values=None):
        """Per-position log marginals given the unmasked positions, shape (B, L, V)."""
        _, alpha, beta, log_z = self._messages(revealed, values)
        log_marg = np.stack([alpha[i] + beta[i] for i in range(self.length)], axis=1)
        return log_marg - log_z[:, None, None], log_z

    def full_stats(self, revealed=None, values=None):
        """Log marginals, log pair marginals over adjacent positions, and log Z."""
        u, alpha, beta, log_z = self._messages(revealed, values)
        L = self.length
        log_marg = np.stack([alpha[i] + beta[i] for i in range(L)], axis=1)
        log_marg = log_marg - log_z[:, None, None]
        pairs = []
        for i in range(L - 1):
            lp = (
                alpha[i][:, :, None]
                + self.pair[:, i]
                + (u[:, i + 1, :] + beta[i + 1])[:, None, :]
            )
            pairs.append(lp - log_z[:, None, None])
        log_pair = np.stack(pairs, axis=1)
        return log_marg, log_pair, log_z

    def entropy(self, revealed=None, values=None):
        """Exact Shannon entropy in nats of the (conditional) chain, shape (B,)."""
        log_marg, log_pair, _ = self.full_stats(revealed, values)
        h_node = _entropy_from_log(log_marg)
        h_pair = _entropy_from_log(log_pair.reshape(self.batch, self.length - 1, -1))
        return h_pair.sum(axis=1) - h_node[:, 1:-1].sum(axis=1)

    def adjacent_mutual_information(self, revealed=None, values=None):
        """Exact I(x_i ; x_{i+1}) for every adjacent pair, shape (B, L-1).

        This is oracle information: a real diffusion model would need extra
        forward passes to estimate it. It is used only to bound how much a
        free, marginals-only budget rule leaves on the table.
        """
        log_marg, log_pair, _ = self.full_stats(revealed, values)
        h_node = _entropy_from_log(log_marg)
        h_pair = _entropy_from_log(log_pair.reshape(self.batch, self.length - 1, -1))
        mi = h_node[:, :-1] + h_node[:, 1:] - h_pair
        return np.maximum(mi, 0.0)

    def nll(self, values):
        """Negative log probability in nats of complete sequences, shape (B,)."""
        _, _, _, log_z = self._messages()
        idx = np.arange(self.batch)[:, None]
        pos = np.arange(self.length)[None, :]
        score = self.unary[idx, pos, values].sum(axis=1)
        left = values[:, :-1]
        right = values[:, 1:]
        edge = np.arange(self.length - 1)[None, :]
        score = score + self.pair[idx, edge, left, right].sum(axis=1)
        return log_z - score


def bursty_regions(rng, batch, length, p_enter=0.12, p_stay=0.78):
    """Two-state Markov process over edges marking hard (coupled) regions.

    Coupling in real text is not spread evenly. It clusters: multi-token names,
    numbers, identifiers and quoted spans are runs of positions that have to be
    decided together, separated by filler that does not. The stationary hard
    fraction is p_enter / (p_enter + 1 - p_stay) and the mean hard run length is
    1 / (1 - p_stay).
    """
    hard = np.zeros((batch, length - 1), dtype=bool)
    state = rng.random(batch) < p_enter / (p_enter + 1.0 - p_stay)
    for e in range(length - 1):
        hard[:, e] = state
        draw = rng.random(batch)
        state = np.where(state, draw < p_stay, draw < p_enter)
    return hard


def random_chain(
    rng,
    batch,
    length,
    vocab,
    unary_scale=2.0,
    easy=0.35,
    hard=2.6,
    jitter=0.3,
    p_enter=0.12,
    p_stay=0.78,
):
    """Sample a batch of chain models whose coupling is bursty along the chain.

    Easy edges get a small random pair potential, so neighbouring positions are
    close to independent. Hard edges get an agreement potential built on a random
    permutation, so the pair is strongly correlated while each marginal on its
    own can still look reasonably confident. That is the case parallel unmasking
    gets wrong: two positions that are individually decided but jointly are not.
    """
    unary = unary_scale * rng.standard_normal((batch, length, vocab))
    is_hard = bursty_regions(rng, batch, length, p_enter, p_stay)
    perm = np.argsort(rng.random((batch, length - 1, vocab)), axis=-1)
    agree = np.eye(vocab)[perm]
    noise = rng.standard_normal((batch, length - 1, vocab, vocab))
    hard_pair = hard * (agree + jitter * noise)
    easy_pair = easy * noise
    pair = np.where(is_hard[:, :, None, None], hard_pair, easy_pair)
    return ChainModel(unary, pair), is_hard
