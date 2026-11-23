"""Pieces shared by the ensemble MCMC samplers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from numpyro_blackjax_samplers._init import initial_particles
from numpyro_blackjax_samplers.model import CompiledModel, compile_model


def compile_for_mcmc(
    model: Callable, model_args: tuple, model_kwargs: dict, prior_factor_sites: tuple
) -> tuple[CompiledModel, Callable]:
    """The compiled model and its log posterior density in unconstrained space.

    The density is ``tempered_logdensity_fn(x, 1)``: one pass through the
    model, with non-finite likelihoods replaced by a large negative number so
    that a bad region is a rejection, not a NaN that poisons the adaptation.
    """
    compiled = compile_model(
        model, model_args, model_kwargs, prior_factor_sites=prior_factor_sites
    )

    def logdensity_fn(position):
        return compiled.tempered_logdensity_fn(position, 1.0)

    return compiled, logdensity_fn


def check_superchains(num_chains: int, superchains: int | None) -> int | None:
    """Validate ``superchains``; return the number of chains per superchain."""
    if superchains is None:
        return None
    if superchains < 2 or num_chains % superchains or num_chains // superchains < 2:
        raise ValueError(
            f"superchains ({superchains}) must be at least 2 and divide num_chains "
            f"({num_chains}) into groups of at least 2 chains."
        )
    return num_chains // superchains


def starting_positions(
    compiled: CompiledModel,
    init: Any,
    rng_key: jax.Array,
    num_chains: int,
    superchains: int | None = None,
) -> Any:
    """Starting positions, leaves ``(num_chains, ...)``; see the samplers' ``init``.

    With ``superchains=K``, K points are drawn and chains ``k*M .. (k+1)*M - 1``
    all start at point k (M = num_chains // K), the layout nested R-hat needs.
    """
    if superchains is not None:
        size = num_chains // superchains
        points = starting_positions(compiled, init, rng_key, superchains)
        return jax.tree.map(lambda x: jnp.repeat(x, size, axis=0), points)
    if isinstance(init, str):
        if init == "uniform":
            leaves, treedef = jax.tree.flatten(compiled.prototype)
            keys = jax.random.split(rng_key, len(leaves))
            draws = [
                jax.random.uniform(
                    k, (num_chains,) + jnp.shape(x), jnp.result_type(x), -2.0, 2.0
                )
                for k, x in zip(keys, leaves)
            ]
            return jax.tree.unflatten(treedef, draws)
        if init == "prior":
            return compiled.sample_prior(rng_key, num_chains)
        raise ValueError(f"init must be 'uniform', 'prior', a result or a dict; got {init!r}.")
    return jax.tree.map(lambda x: x[0], initial_particles(init, rng_key, 1, num_chains))


def sample_chains(
    rng_key: jax.Array,
    step_fn: Callable,
    states: Any,
    num_samples: int,
    thinning: int,
) -> tuple[Any, tuple]:
    """Run all chains with a fixed kernel; keep every ``thinning``-th state.

    Returns the final states and, with leading axes ``(num_chains,
    num_samples)``: positions, mean acceptance rate, any-divergent flag and
    total leapfrog steps of the transitions behind each kept draw.
    """
    num_chains = jax.tree.leaves(states.position)[0].shape[0]

    def transition(states, key):
        states, info = jax.vmap(step_fn)(jax.random.split(key, num_chains), states)
        steps = getattr(info, "num_integration_steps", None)
        steps = jnp.ones(num_chains, jnp.int32) if steps is None else steps
        return states, (info.acceptance_rate, info.is_divergent, steps)

    def draw(states, key):
        states, (accept, divergent, steps) = jax.lax.scan(
            transition, states, jax.random.split(key, thinning)
        )
        return states, (states.position, accept.mean(0), divergent.any(0), steps.sum(0))

    states, (positions, accept, divergent, steps) = jax.lax.scan(
        draw, states, jax.random.split(rng_key, num_samples)
    )

    def chains_first(x):
        return jnp.swapaxes(x, 0, 1)

    return states, (
        jax.tree.map(chains_first, positions),
        chains_first(accept),
        chains_first(divergent),
        chains_first(steps),
    )
