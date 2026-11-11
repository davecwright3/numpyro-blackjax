"""Mutation kernels for SMC: an MCMC kernel together with its tuning rule.

A :class:`Mutation` moves a population of equally weighted particles under a
target log density and carries its own tuning parameters from one SMC step to
the next. It knows nothing about tempering or about NumPyro.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from numpyro_blackjax_samplers.geometry import all_finite, resolve_metric_estimator

__all__ = ["HMCParams", "Mutation", "MutationInfo", "hmc_mutation", "map_particles"]


class Mutation(NamedTuple):
    """An MCMC move over a particle population plus its tuning state.

    init
        ``(particles, logdensity_fn, batch_size) -> params``. Initial tuning
        state, computed from the starting population and its target.
    apply
        ``(rng_key, particles, logdensity_fn, params, batch_size) ->
        (particles, params, MutationInfo)``. The particles must be equally
        weighted draws from (approximately) ``logdensity_fn``.
    """

    init: Callable
    apply: Callable


class MutationInfo(NamedTuple):
    """Diagnostics of one mutation, each of shape ``(num_mcmc_steps,)``."""

    acceptance_rate: jax.Array  # mean over particles
    acceptance_rate_p10: jax.Array  # 10th percentile over particles
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array


class HMCParams(NamedTuple):
    inverse_mass_matrix: Any
    log_step_size: jax.Array


def map_particles(fn: Callable, batch_size: int) -> Callable:
    """``vmap`` over the leading (particle) axis, or sequential batches of
    ``batch_size`` particles when ``batch_size > 0`` to bound peak memory."""
    if batch_size > 0:
        return lambda *args: jax.lax.map(
            lambda a: fn(*a), args, batch_size=batch_size
        )
    return jax.vmap(fn)


def _ravel_particles(tree) -> jax.Array:
    return jax.vmap(lambda x: ravel_pytree(x)[0])(tree)


def hmc_mutation(
    metric: str | Callable = "fisher_diag",
    *,
    num_mcmc_steps: int = 5,
    target_acceptance_rate: float = 0.8,
    trajectory_length: float = math.pi / 2,
    max_num_integration_steps: int = 64,
    step_size_jitter: float = 0.2,
    adaptation_rate: float = 1.0,
    initial_step_size: float | None = None,
    cross_fit: bool = True,
) -> Mutation:
    r"""Fixed-length HMC, retuned from the particle population at every SMC step.

    Tuning, all shared across particles:

    - **Metric.** Re-estimated at the start of each mutation from the particles
      and the gradients of the *current* target at them (see
      :mod:`~numpyro_blackjax_samplers.geometry`).
    - **Step size.** After each of the ``num_mcmc_steps`` sweeps,
      :math:`\log\epsilon \mathrel{+}= \text{rate}\,(\bar a - a^*)` with
      :math:`\bar a` the mean acceptance rate over particles. Because the metric
      is re-estimated per temperature, the step size is in metric-normalised
      units and carries over between temperatures. Each particle's step size is
      jittered by ``±step_size_jitter`` to avoid resonances.
    - **Trajectory length.** ``trajectory_length`` is in metric-normalised
      units, where a well-preconditioned target has unit scale. The number of
      leapfrog steps is ``ceil(trajectory_length / step_size)``, capped at
      ``max_num_integration_steps``, so trajectories do not shorten as the
      step size shrinks.

    Cross-fitting
    -------------
    A metric estimated from the particles it is then used to move makes each
    particle's kernel depend on that particle. This biases the evidence
    estimate low, by an amount that grows with the number of metric parameters
    per particle and with the step size. Measured on isotropic Gaussian
    targets with 1000 particles and a ``dense`` metric: about -0.16 in log Z
    in 30 dimensions at the default acceptance target, and about -0.14 in 10
    dimensions at a target of 0.65. With ``cross_fit=True`` (default) the
    population is split in two and each half is moved with the metric
    estimated from the other half. In the same experiments this reduced the
    bias to within about two standard errors of zero (+0.04 +- 0.02 and
    -0.04 +- 0.01). The price is that each metric is estimated from half the
    particles. Diagonal metrics showed no measurable bias either way.

    The step size is still adapted from the whole population within a
    mutation; that is a single shared scalar and its effect is negligible.
    """
    estimator = resolve_metric_estimator(metric)
    kernel = blackjax.hmc.build_kernel()

    def estimate_one(states, previous):
        estimate = estimator(
            _ravel_particles(states.position), _ravel_particles(states.logdensity_grad)
        )
        if previous is None:
            return estimate
        ok = all_finite(estimate)
        return jax.tree.map(lambda new, old: jnp.where(ok, new, old), estimate, previous)

    def halves(tree):
        half = jax.tree.leaves(tree)[0].shape[0] // 2
        return (
            jax.tree.map(lambda x: x[:half], tree),
            jax.tree.map(lambda x: x[half:], tree),
        )

    def estimate_metric(states, previous):
        """One metric, or with ``cross_fit`` a pair: entry ``k`` is estimated
        from half ``k`` of the particles and used to move the *other* half."""
        if not cross_fit:
            return estimate_one(states, previous)
        first, second = halves(states)
        previous = (None, None) if previous is None else previous
        return estimate_one(first, previous[0]), estimate_one(second, previous[1])

    def init_states(particles, logdensity_fn, batch_size):
        return map_particles(lambda x: blackjax.hmc.init(x, logdensity_fn), batch_size)(
            particles
        )

    def init(particles, logdensity_fn, batch_size: int = 0) -> HMCParams:
        states = init_states(particles, logdensity_fn, batch_size)
        flat = _ravel_particles(particles)
        dim = flat.shape[1]
        step_size = dim**-0.25 if initial_step_size is None else initial_step_size
        return HMCParams(
            inverse_mass_matrix=estimate_metric(states, None),
            log_step_size=jnp.asarray(math.log(step_size), flat.dtype),
        )

    def apply(rng_key, particles, logdensity_fn, params: HMCParams, batch_size: int = 0):
        states = init_states(particles, logdensity_fn, batch_size)
        inverse_mass_matrix = estimate_metric(states, params.inverse_mass_matrix)
        num_particles = states.logdensity.shape[0]
        dtype = states.logdensity.dtype

        def sweep(carry, key):
            states, log_step_size = carry
            step_size = jnp.exp(log_step_size)
            num_integration_steps = jnp.clip(
                jnp.ceil(trajectory_length / step_size), 1, max_num_integration_steps
            ).astype(jnp.int32)

            jitter_key, kernel_key = jax.random.split(key)
            jitter = jax.random.uniform(
                jitter_key,
                (num_particles,),
                dtype,
                1.0 - step_size_jitter,
                1.0 + step_size_jitter,
            )

            def one(metric, key, state, factor):
                state, info = kernel(
                    key,
                    state,
                    logdensity_fn,
                    step_size * factor,
                    metric,
                    num_integration_steps,
                )
                return state, info.acceptance_rate, info.is_divergent

            keys = jax.random.split(kernel_key, num_particles)
            if cross_fit:
                first, second = halves((keys, states, jitter))
                moved = [
                    map_particles(partial(one, metric), batch_size)(*group)
                    for group, metric in (
                        (first, inverse_mass_matrix[1]),
                        (second, inverse_mass_matrix[0]),
                    )
                ]
                states, acceptance, divergent = jax.tree.map(
                    lambda a, b: jnp.concatenate([a, b]), *moved
                )
            else:
                states, acceptance, divergent = map_particles(
                    partial(one, inverse_mass_matrix), batch_size
                )(keys, states, jitter)
            acceptance = jnp.where(jnp.isfinite(acceptance), acceptance, 0.0)
            mean_acceptance = jnp.mean(acceptance)
            log_step_size = log_step_size + adaptation_rate * (
                mean_acceptance - target_acceptance_rate
            )
            info = MutationInfo(
                acceptance_rate=mean_acceptance,
                acceptance_rate_p10=jnp.quantile(acceptance, 0.1),
                step_size=step_size,
                num_integration_steps=num_integration_steps,
                num_divergent=jnp.sum(divergent),
            )
            return (states, log_step_size), info

        (states, log_step_size), info = jax.lax.scan(
            sweep, (states, params.log_step_size), jax.random.split(rng_key, num_mcmc_steps)
        )
        return states.position, HMCParams(inverse_mass_matrix, log_step_size), info

    return Mutation(init, apply)
