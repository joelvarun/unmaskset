"""Batched parallel unmasking decode loop.

Every iteration is one model forward pass. The selector decides which masked
positions are committed on that pass, and each committed position is sampled
independently from its own marginal. Committing one position per pass is exact
ancestral sampling from the reference model; committing more trades forward
passes for the error of replacing the joint by a product of marginals.
"""

import numpy as np


def decode(model, selector, rng, max_steps=None):
    """Run a full decode for every instance in the batch.

    Returns the sampled sequences (B, L) and the number of forward passes each
    instance consumed (B,).
    """
    batch, length, vocab = model.batch, model.length, model.vocab
    revealed = np.zeros((batch, length), dtype=bool)
    values = np.zeros((batch, length), dtype=np.int64)
    passes = np.zeros(batch, dtype=np.int64)
    selector.reset()
    limit = max_steps if max_steps is not None else length

    for _ in range(limit):
        active = ~revealed.all(axis=1)
        if not active.any():
            break
        log_marg, _ = model.marginals(revealed, values)
        probs = np.exp(log_marg)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        passes += active

        selected = selector(probs, revealed, active, model, values) & ~revealed
        selected &= active[:, None]
        if not selected.any():
            raise RuntimeError("selector made no progress")

        draw = rng.random((batch, length, 1))
        cdf = np.cumsum(probs, axis=-1)
        sampled = (cdf < draw).sum(axis=-1)
        sampled = np.minimum(sampled, vocab - 1)
        values = np.where(selected, sampled, values)
        revealed |= selected

    if not revealed.all():
        raise RuntimeError("decode did not finish within the step limit")
    return values, passes
