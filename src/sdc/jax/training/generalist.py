"""`training/context.py` and `agents/base.relabel` on the device, for the JAX trainer.

The JAX env runs one physics model per run, so the curriculum's "drift mixed in" stage has
nothing to mix: the JAX trainer goes from "fixed" straight to "weights sampled" (`jax_stage`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sdc.sim import rewards
from sdc.training.context import STAGES, GeneralistSettings

SAMPLED = STAGES.index("weights sampled")  # the stage that draws each episode's weights


def jax_stage(stage: int) -> int:
    """The stage the JAX trainer runs for a curriculum stage: drift mixing is skipped."""
    return SAMPLED if stage == STAGES.index("drift mixed in") else stage


def sample_weights(s: GeneralistSettings, gamma: float, key: jax.Array, k: int) -> jax.Array:
    """`context.sample_weights`: (k, len(TERMS)) weights in the order of rewards.TERMS."""
    keys = iter(jax.random.split(key, 8))

    def draw(lo_hi: tuple[float, float]) -> jax.Array:
        return jax.random.uniform(next(keys), (k,), minval=lo_hi[0], maxval=lo_hi[1])

    crash = draw(s.crash)
    time = crash * (1 - gamma) * draw(s.time_factor)
    columns = [draw(s.progress), draw(s.speed), time, crash, draw(s.drift), draw(s.jerk)]
    return jnp.stack([*columns, draw(s.g_force), draw(s.danger)], axis=1)


def combine(terms: jax.Array, weights: jax.Array) -> jax.Array:
    """`rewards.combine`: reward from terms (..., T) and weights (..., T)."""
    signs = jnp.asarray(rewards.SIGNS, terms.dtype)
    return (terms * weights * signs).sum(axis=-1) / jnp.abs(weights).sum(axis=-1)


def relabel(
    context: jax.Array, terms: jax.Array, weights: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """`agents.base.relabel`: rewards and contexts for new weights. Rows of NaN keep the
    weights they were driven with, which the context holds."""
    t = len(rewards.TERMS)
    weights = jnp.where(jnp.isnan(weights), context[:, -t:], weights)
    scaled = weights / jnp.abs(weights).sum(axis=1, keepdims=True)
    context = context.at[:, -t:].set(scaled.astype(context.dtype))
    return combine(terms, weights).astype(jnp.float32), context
