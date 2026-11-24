r"""Persistent sampling (Karamanis et al. 2025) in the order reweight, resample, move.

Persistent sampling keeps the particles of every iteration. To move from
:math:`\lambda_{t-1}` to :math:`\lambda_t` it resamples :math:`N` particles
from *all* :math:`tN` stored ones, weighted by multiple importance sampling
against the mixture of the previous tempered targets (their Eqs. 14-16):

.. math::

    w_{i} \propto \frac{L(x_i)^{\lambda_t}}
        {\frac1t \sum_{j<t} L(x_i)^{\lambda_j} / \hat Z_j}, \qquad
    \hat Z_t = \frac{1}{tN} \sum_i w_i.

The mutation is then tuned on the resampled particles and moves them, as in
:mod:`~numpyro_blackjax_samplers.smc.step` (D1). The moved particles are
stored as row :math:`t`.

Blackjax's ``blackjax.smc.persistent_sampling`` and
``adaptive_persistent_sampling`` implement the same algorithm. This module
differs from them as follows:

- the mutation is tuned on the resampled particles (Blackjax fixes the MCMC
  parameters at build time);
- each stored particle's log denominator
  :math:`\log \sum_{j<t} L^{\lambda_j} / \hat Z_j` does not depend on the
  candidate :math:`\lambda_t`, so it is kept and updated by one term per
  iteration. Weights, :math:`\hat Z` and the ESS then cost :math:`O(TN)`, not
  :math:`O(T^2 N)`, per evaluation of the temperature solver;
- stored log likelihoods are centred. The kernel subtracts a reference
  :math:`c` from every :math:`\ell` and :math:`\lambda_j c` from every
  :math:`\log \hat Z_j`. This leaves the weights unchanged and keeps
  :math:`\lambda_j \ell - \log \hat Z_j` free of cancellation when
  :math:`|\log L|` is large. :math:`c` follows the largest log likelihood of
  the newest particles;
- the run starts from ``floor(target_ess) + 1`` batches of prior draws
  (all rows at :math:`\lambda = 0`), so that the first temperature step has
  a solution instead of repeating MCMC at :math:`\lambda = 0`.

The prior need not be normalised. The weights use only :math:`\ell`,
:math:`\lambda_j` and :math:`\hat Z_j`, so an unnormalised starting density
makes :math:`\log Z` relative to its normaliser.

This module follows Blackjax's ``init`` and ``build_kernel`` conventions and
does not depend on NumPyro.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from blackjax.smc import resampling, solver
from jax.scipy.special import logsumexp

from numpyro_blackjax_samplers.kernels import Mutation, map_particles
from numpyro_blackjax_samplers.smc.step import _zero_likelihood_threshold

__all__ = [
    "PersistentInfo",
    "PersistentState",
    "build_kernel",
    "init",
    "log_weights",
    "num_initial_rows",
]


class PersistentState(NamedTuple):
    """All particles so far, in fixed-size buffers of ``num_rows_max`` rows.

    Rows ``>= num_rows`` are unused. Log likelihoods and ``log_Z`` are
    centred, as described in the module docstring. ``centre`` is the
    reference value :math:`c`.
    """

    positions: Any  # leaves (num_rows_max, N, ...)
    loglikelihood: jax.Array  # (num_rows_max, N), centred
    log_denominator: jax.Array  # (num_rows_max, N): log sum_j L^lambda_j / Z_j
    log_Z: jax.Array  # (num_rows_max,), centred
    tempering_schedule: jax.Array  # (num_rows_max,)
    num_rows: jax.Array  # number of filled rows
    centre: jax.Array
    mutation_params: Any

    @property
    def tempering_param(self) -> jax.Array:
        return self.tempering_schedule[self.num_rows - 1]


class PersistentInfo(NamedTuple):
    tempering_param: jax.Array
    log_Z: jax.Array  # estimate of log Z at the new temperature (uncentred)
    ess: jax.Array  # ESS of the resampling weights, in particles
    ess_after: jax.Array  # ESS at the new temperature including the new row
    mutation_info: Any


def num_initial_rows(target_ess: float) -> int:
    """Number of batches of prior draws that a run without ``init`` starts from."""
    return int(math.floor(target_ess)) + 1


def _dtype(x):
    return jnp.result_type(x.dtype, float)


def log_weights(state: PersistentState, tempering_param, num_rows=None) -> jax.Array:
    """Log MIS weights of every stored particle for the target at ``tempering_param``.

    The mixture uses the first ``num_rows`` rows, by default all filled rows.
    The weights are unnormalised, and ``-inf`` for unused rows. Their
    ``logsumexp`` minus ``log(num_rows * N)`` is the centred ``log Z``
    estimate.
    """
    num_rows = state.num_rows if num_rows is None else num_rows
    rows = jnp.arange(state.loglikelihood.shape[0])[:, None]
    lw = (
        tempering_param * state.loglikelihood
        - state.log_denominator
        + jnp.log(num_rows.astype(state.loglikelihood.dtype))
    )
    return jnp.where(rows < num_rows, lw, -jnp.inf)


def _log_ess(lw):
    lw = lw - jax.lax.stop_gradient(jnp.max(lw))
    return 2 * logsumexp(lw) - logsumexp(2 * lw)


def init(
    particles: Any,
    loglikelihood_fn: Callable,
    logprior_fn: Callable,
    mutation: Mutation,
    *,
    num_initial_rows: int,
    max_steps: int,
    batch_size: int = 0,
) -> PersistentState:
    """Build the initial state from exact draws of the target at lambda = 0.

    That target is the prior, or the reference posterior on a reference path.
    ``particles`` has leaves of shape ``(num_initial_rows * N, ...)``.
    """
    leaves = jax.tree.leaves(particles)
    num_particles = leaves[0].shape[0] // num_initial_rows
    num_rows_max = num_initial_rows + max_steps

    loglikelihood = map_particles(loglikelihood_fn, batch_size)(particles)
    dtype = _dtype(loglikelihood)
    loglikelihood = loglikelihood.astype(dtype).reshape(num_initial_rows, num_particles)
    alive = loglikelihood > _zero_likelihood_threshold(dtype)
    centre = jnp.max(jnp.where(alive, loglikelihood, -jnp.inf))
    centre = jnp.where(jnp.isfinite(centre), centre, 0.0)

    def pad(x, fill=0):
        shape = (num_rows_max - x.shape[0],) + x.shape[1:]
        return jnp.concatenate([x, jnp.full(shape, fill, x.dtype)])

    positions = jax.tree.map(
        lambda x: pad(x.reshape((num_initial_rows, num_particles) + x.shape[1:])),
        particles,
    )
    first_row = jax.tree.map(lambda x: x[0], positions)
    return PersistentState(
        positions=positions,
        loglikelihood=pad(loglikelihood - centre),
        # every row so far is at lambda = 0 with Z = 1: sum_j 1 = num_initial_rows
        log_denominator=pad(
            jnp.full((num_initial_rows, num_particles), math.log(num_initial_rows), dtype),
            -jnp.inf,
        ),
        log_Z=jnp.zeros((num_rows_max,), dtype),
        tempering_schedule=jnp.zeros((num_rows_max,), dtype),
        num_rows=jnp.asarray(num_initial_rows, jnp.int32),
        centre=centre,
        mutation_params=mutation.init(first_row, logprior_fn, batch_size),
    )


def build_kernel(
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    mutation: Mutation,
    *,
    target_ess: float = 2.0,
    resampling_fn: Callable = resampling.systematic,
    root_solver: Callable = solver.dichotomy,
    batch_size: int = 0,
    tempered_logdensity_fn: Callable | None = None,
) -> Callable:
    """Build ``kernel(rng_key, state) -> (state, info)``.

    ``target_ess`` is the effective sample size of the persistent ensemble to
    aim for, as a multiple of the number of particles. It may exceed 1. The
    kernel scales it by the fraction of stored particles with nonzero
    likelihood, and caps it at their number.
    ``tempered_logdensity_fn(position, tempering_param)`` is the mutation's
    target. It defaults to ``logprior_fn + tempering_param *
    loglikelihood_fn``. Pass ``CompiledModel.tempered_logdensity_fn`` so that
    a reference path evaluates each model only once.
    """
    if tempered_logdensity_fn is None:

        def _prior_plus_tempered_likelihood(position, tempering_param):
            return logprior_fn(position) + tempering_param * loglikelihood_fn(position)

        tempered_logdensity_fn = _prior_plus_tempered_likelihood

    def kernel(rng_key, state: PersistentState) -> tuple[PersistentState, PersistentInfo]:
        resampling_key, permutation_key, mutation_key = jax.random.split(rng_key, 3)
        num_rows_max, num_particles = state.loglikelihood.shape
        dtype = state.loglikelihood.dtype
        t = state.num_rows
        previous = state.tempering_param
        rows = jnp.arange(num_rows_max)
        filled = rows < t

        # ---- choose the next temperature -------------------------------
        alive = (state.loglikelihood + state.centre > _zero_likelihood_threshold(dtype)) & filled[:, None]
        num_alive = jnp.sum(alive)
        target = jnp.log(
            target_ess * num_particles * num_alive / (t * num_particles)
        ).astype(dtype)
        # ESS can never exceed the number of live stored particles
        target = jnp.minimum(target, jnp.log(num_alive.astype(dtype)))
        max_delta = 1.0 - previous

        def objective(delta):
            return _log_ess(log_weights(state, previous + delta)) - target

        delta = jnp.nan_to_num(root_solver(objective, 0.0, max_delta))
        delta = jnp.clip(delta, 0.0, max_delta)
        tempering_param = jnp.where(
            (delta >= max_delta) | (previous >= 1.0), 1.0, previous + delta
        ).astype(dtype)

        # ---- reweight and resample from the whole ensemble ---------------
        lw = log_weights(state, tempering_param)
        log_total = logsumexp(lw)
        log_Z_t = log_total - jnp.log((t * num_particles).astype(dtype))
        ess = jnp.exp(_log_ess(lw))
        flat_weights = jnp.exp(lw - log_total).reshape(-1)

        # Random relabelling before resampling, as in step.py. Copies of one
        # ancestor end up contiguous and ancestors in random order, so the
        # cross-fitting halves are random with respect to lineage.
        permutation = jax.random.permutation(permutation_key, flat_weights.shape[0])
        ancestors = permutation[
            resampling_fn(resampling_key, flat_weights[permutation], num_particles)
        ]
        particles = jax.tree.map(
            lambda x: x.reshape((-1,) + x.shape[2:])[ancestors], state.positions
        )

        # ---- tune and move ----------------------------------------------
        def logdensity_fn(position):
            return tempered_logdensity_fn(position, tempering_param)

        particles, mutation_params, mutation_info = mutation.apply(
            mutation_key, particles, logdensity_fn, state.mutation_params, batch_size
        )
        new_loglikelihood = map_particles(loglikelihood_fn, batch_size)(particles).astype(dtype)

        # ---- re-centre ------------------------------------------------------
        new_alive = new_loglikelihood > _zero_likelihood_threshold(dtype)
        new_centre = jnp.max(jnp.where(new_alive, new_loglikelihood, -jnp.inf))
        new_centre = jnp.where(jnp.isfinite(new_centre), new_centre, state.centre)
        shift = new_centre - state.centre
        loglikelihood = jnp.where(filled[:, None], state.loglikelihood - shift, 0.0)
        log_Z = jnp.where(filled, state.log_Z - state.tempering_schedule * shift, 0.0)
        log_Z_t = log_Z_t - tempering_param * shift
        new_row = new_loglikelihood - new_centre

        # ---- store the new row and update the denominators -----------------
        new_denominator = logsumexp(
            jnp.where(
                filled[:, None],
                state.tempering_schedule[:, None] * new_row[None] - log_Z[:, None],
                -jnp.inf,
            ),
            axis=0,
        )
        loglikelihood = loglikelihood.at[t].set(new_row)
        log_denominator = state.log_denominator.at[t].set(new_denominator)
        log_Z = log_Z.at[t].set(log_Z_t)
        schedule = state.tempering_schedule.at[t].set(tempering_param)
        included = (rows <= t)[:, None]
        log_denominator = jnp.where(
            included,
            jnp.logaddexp(log_denominator, tempering_param * loglikelihood - log_Z_t),
            -jnp.inf,
        )
        positions = jax.tree.map(
            lambda buffer, x: buffer.at[t].set(x.astype(buffer.dtype)),
            state.positions,
            particles,
        )

        new_state = PersistentState(
            positions,
            loglikelihood,
            log_denominator,
            log_Z,
            schedule,
            t + 1,
            new_centre,
            mutation_params,
        )
        ess_after = jnp.exp(_log_ess(log_weights(new_state, tempering_param)))
        info = PersistentInfo(
            tempering_param,
            log_Z_t + tempering_param * new_centre,
            ess,
            ess_after,
            mutation_info,
        )
        return new_state, info

    return kernel
