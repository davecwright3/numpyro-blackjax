r"""One step of adaptive tempered SMC, in the order reweight, resample, move.

The targets are :math:`\pi_\lambda(x) \propto p_0(x)\,L(x)^\lambda` for
:math:`\lambda` from 0 to 1. The state holds *equally weighted* particles from
:math:`\pi_{\lambda_{t-1}}` and their cached log likelihoods. One step:

1. Choose :math:`\delta` so that the effective sample size of the incremental
   weights :math:`L(x_i)^\delta` equals ``target_ess`` times the fraction of
   particles with nonzero likelihood. This needs no likelihood evaluations,
   because the log likelihoods are cached.
2. Accumulate the evidence increment
   :math:`\log \tfrac1N \sum_i L(x_i)^\delta`.
3. Resample.
4. Move the particles with an MCMC kernel that targets
   :math:`\pi_{\lambda_t}`, :math:`\lambda_t = \lambda_{t-1} + \delta`, tuned
   from the resampled population.

``blackjax.smc.tempered`` runs the same Feynman-Kac model in the order
resample, move, reweight. There the move targets the *previous* temperature
and the state is weighted. With the order used here, the first step spends no
MCMC on exact prior draws, the final particles are equally weighted and have
been moved under the posterior, and the kernel is tuned on the same target
that it then moves the particles under.

This module follows Blackjax's ``init`` and ``build_kernel`` conventions and
does not depend on NumPyro.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from blackjax.smc import ess, resampling, solver
from jax.scipy.special import logsumexp

from numpyro_blackjax_samplers.kernels import Mutation, map_particles

__all__ = ["TemperedInfo", "TemperedState", "build_kernel", "init"]


class TemperedState(NamedTuple):
    """Equally weighted particles from the target at ``tempering_param``."""

    particles: Any
    loglikelihood: jax.Array
    tempering_param: jax.Array
    mutation_params: Any


class TemperedInfo(NamedTuple):
    ancestors: jax.Array
    log_evidence_increment: jax.Array
    mutation_info: Any


def _zero_likelihood_threshold(dtype) -> float:
    """Log likelihoods below this are treated as zero likelihood.

    The threshold is ten times closer to zero than the floor that
    ``compile_model`` substitutes for non-finite log likelihoods,
    ``-1e-6 * finfo.max``. Floored values therefore count as zero likelihood.
    """
    return -1e-7 * float(jnp.finfo(dtype).max)


def init(
    particles: Any,
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    mutation: Mutation,
    batch_size: int = 0,
) -> TemperedState:
    """Build the initial state from exact draws of the target at lambda = 0.

    That target is the prior, or the reference posterior on a reference path.
    ``particles`` has leaves of shape ``(N, ...)``.
    """
    loglikelihood = map_particles(loglikelihood_fn, batch_size)(particles)
    return TemperedState(
        particles=particles,
        loglikelihood=loglikelihood,
        tempering_param=jnp.zeros((), loglikelihood.dtype),
        mutation_params=mutation.init(particles, logprior_fn, batch_size),
    )


def build_kernel(
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    mutation: Mutation,
    *,
    target_ess: float = 0.9,
    resampling_fn: Callable = resampling.systematic,
    root_solver: Callable = solver.dichotomy,
    batch_size: int = 0,
    tempered_logdensity_fn: Callable | None = None,
) -> Callable:
    """Build ``kernel(rng_key, state) -> (state, info)``.

    Parameters
    ----------
    logprior_fn, loglikelihood_fn
        Log densities of a single particle. ``loglikelihood_fn`` must return
        finite values.
    mutation
        The MCMC move and its tuning rule.
    target_ess
        Target effective sample size of the incremental weights, as a fraction
        of the particles with nonzero likelihood. Values closer to 1 give more,
        smaller temperature steps.
    resampling_fn
        A Blackjax resampling scheme ``(rng_key, weights, num_samples) ->
        indices``.
    root_solver
        A Blackjax root solver, used to find the temperature increment.
    batch_size
        If positive, evaluate particles in sequential batches of this size.
    tempered_logdensity_fn
        ``(position, tempering_param) -> scalar``, the tempered target used by
        the mutation. Defaults to ``logprior_fn + tempering_param *
        loglikelihood_fn``. Pass ``CompiledModel.tempered_logdensity_fn`` so
        that a reference path evaluates each model only once.
    """
    if tempered_logdensity_fn is None:

        def _prior_plus_tempered_likelihood(position, tempering_param):
            return logprior_fn(position) + tempering_param * loglikelihood_fn(position)

        tempered_logdensity_fn = _prior_plus_tempered_likelihood

    def kernel(rng_key, state: TemperedState) -> tuple[TemperedState, TemperedInfo]:
        resampling_key, mutation_key = jax.random.split(rng_key)
        num_particles = state.loglikelihood.shape[0]

        # Particles with numerically zero likelihood lose all their weight for
        # any delta > 0. They cap the reachable effective sample size at the
        # number of remaining particles, so the target is taken relative to
        # that number. Without this, a likelihood that vanishes on part of the
        # prior would stall the schedule at delta near 0.
        alive = state.loglikelihood > _zero_likelihood_threshold(
            state.loglikelihood.dtype
        )
        alive_fraction = jnp.maximum(jnp.mean(alive), 1.0 / num_particles)

        max_delta = 1.0 - state.tempering_param
        delta = ess.ess_solver(
            lambda loglikelihood: loglikelihood,
            state.loglikelihood,
            target_ess * alive_fraction,
            max_delta,
            root_solver,
        )
        delta = jnp.clip(delta, 0.0, max_delta)
        # land exactly on 1 rather than within rounding of it
        tempering_param = jnp.where(
            delta >= max_delta, 1.0, state.tempering_param + delta
        ).astype(state.tempering_param.dtype)

        log_weights = delta * state.loglikelihood
        log_total = logsumexp(log_weights)
        log_evidence_increment = log_total - jnp.log(num_particles)
        weights = jnp.exp(log_weights - log_total)

        # Resample through a random relabelling of the particles. Blackjax's
        # resampling schemes return sorted indices, so afterwards the copies of
        # one ancestor are contiguous and the ancestors appear in random order.
        # A mutation that splits the population by position (cross-fitting)
        # then gets two halves that are random with respect to lineage, and so
        # to modes, while sharing at most one ancestor.
        permutation_key, resampling_key = jax.random.split(resampling_key)
        permutation = jax.random.permutation(permutation_key, num_particles)
        ancestors = permutation[
            resampling_fn(resampling_key, weights[permutation], num_particles)
        ]
        particles = jax.tree.map(lambda x: x[ancestors], state.particles)

        def logdensity_fn(position):
            return tempered_logdensity_fn(position, tempering_param)

        particles, mutation_params, mutation_info = mutation.apply(
            mutation_key, particles, logdensity_fn, state.mutation_params, batch_size
        )
        loglikelihood = map_particles(loglikelihood_fn, batch_size)(particles)

        new_state = TemperedState(
            particles, loglikelihood, tempering_param, mutation_params
        )
        return new_state, TemperedInfo(
            ancestors, log_evidence_increment, mutation_info
        )

    return kernel
