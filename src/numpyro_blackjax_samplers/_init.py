"""Starting positions for a run that does not start from the prior."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from numpyro_blackjax_samplers.results import (
    EnsembleResult,
    MCMCResult,
    PersistentSMCResult,
    TemperedSMCResult,
)


def _pools(init: Any, rng_key: jax.Array) -> list:
    """Return equally weighted unconstrained particle sets, one per source run."""
    if isinstance(init, TemperedSMCResult):
        return [jax.tree.map(lambda x: x[r], init.particles) for r in range(init.num_runs)]
    if isinstance(init, PersistentSMCResult):
        return [
            init.resampled_positions(r, rng_key=jax.random.fold_in(rng_key, r))
            for r in range(init.num_runs)
        ]
    if isinstance(init, MCMCResult):
        # all draws of all chains, pooled
        return [jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), init.positions)]
    if isinstance(init, EnsembleResult):
        return [init.positions]
    from numpyro_blackjax_samplers.nested import NestedSamplingResult

    if isinstance(init, NestedSamplingResult):
        return [init.resampled_positions(rng_key=rng_key)]
    if isinstance(init, dict):
        return [init]
    raise TypeError(
        "init must be a TemperedSMCResult, a PersistentSMCResult, an MCMCResult, "
        "an EnsembleResult, a NestedSamplingResult, or a dict of unconstrained "
        "positions keyed by site with leaves (num_particles, ...)."
    )


def initial_particles(init: Any, rng_key: jax.Array, num_runs: int, num_particles: int):
    """Return starting particles for every run.

    The leaves have shape ``(num_runs, num_particles, ...)``.

    If ``init`` has one set of particles per run, run ``r`` starts from set
    ``r``, which keeps replicate runs independent. Otherwise all sets are
    pooled and every run draws from the pool. A set of the wrong size is
    subsampled without replacement, or resampled with replacement if it is
    too small.
    """
    pool_key, draw_key = jax.random.split(rng_key)
    pools = _pools(init, pool_key)
    if len(pools) != num_runs:
        pools = [jax.tree.map(lambda *xs: jnp.concatenate(xs), *pools)] * num_runs
    out = []
    for r, pool in enumerate(pools):
        size = jax.tree.leaves(pool)[0].shape[0]
        if size == num_particles:
            out.append(pool)
            continue
        key = jax.random.fold_in(draw_key, r)
        idx = jax.random.choice(key, size, (num_particles,), replace=size < num_particles)
        out.append(jax.tree.map(lambda x: x[idx], pool))
    return jax.tree.map(lambda *xs: jnp.stack(xs), *out)
