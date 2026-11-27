"""ChEES warmup with a within-chain mass matrix, and a per-chain first phase.

Blackjax's ``chees_adaptation(mass_matrix_estimation="diagonal")`` pools the
positions of all chains into one variance estimate. While the chains are still
spread out, that estimate includes the spread *between* chains as well as the
posterior width, and comes out far too wide. Dual averaging then drives the step
size towards zero. The slow-direction length floor uses the same inflated
covariance, so it lengthens the trajectory.

:func:`within_chain_chees_warmup` runs Blackjax's warmup with the metric
estimated *within* each chain: each chain's variance about its own mean, averaged
over chains. That estimate does not include the spread between chains. Step size,
trajectory length and the length floor are tuned as in Blackjax. Only the variance
estimator differs.

:func:`independent_warmup` and :func:`settle_chains` run the first warmup phase
of :class:`~numpyro_blackjax.mcmc.ChEES`, in which each chain tunes its
own step size and metric.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.adaptation import chees_adaptation as bj
from blackjax.adaptation.metric_buffers import MomentBlock
from blackjax.base import AdaptationAlgorithm
from blackjax.mcmc import dynamic_hmc, hmc
from blackjax.optimizers.dual_averaging import dual_averaging

from numpyro_blackjax._compat import (
    LENGTH_FLOOR_FINAL_POWER_ITERATIONS,
    LENGTH_FLOOR_RECOMPUTE_INTERVAL,
    apply_length_floor,
    eig_state_init,
    mass_matrix_engagement_threshold,
    recompute_eig_state,
)

__all__ = [
    "SettledChains",
    "healthy_start",
    "independent_warmup",
    "settle_chains",
    "within_chain_chees_warmup",
]

# Smallest number of draws per chain before a chain's variance is used.
MIN_DRAWS_PER_CHAIN = 10


class _Info(NamedTuple):
    acceptance_rate: jax.Array
    num_integration_steps: jax.Array


class _AdaptState(NamedTuple):
    step_size: jax.Array


class WarmupTrace(NamedTuple):
    """Per-step trace, laid out like Blackjax's filtered adaptation info."""

    info: _Info
    adaptation_state: _AdaptState


class SettledChains(NamedTuple):
    """Result of :func:`settle_chains`."""

    states: hmc.HMCState  # final states
    step_sizes: jax.Array  # (C,) per chain
    inverse_mass_matrices: jax.Array  # (C, D) per chain
    extensions: jax.Array  # extra blocks run
    gradients: jax.Array  # (C,) per chain
    last_acceptance: jax.Array  # (C,) mean over the last half of the last block
    acceptance: jax.Array  # per transition, mean over chains; NaN after the last block
    step_size: jax.Array  # per transition, median over chains; NaN after the last block


class _Moments(NamedTuple):
    count: jax.Array  # draws per chain in the window, scalar
    mean: jax.Array  # (num_chains, num_dim)
    m2: jax.Array  # (num_chains, num_dim): sums of squared deviations
    m2_full: jax.Array | None  # (num_dim, num_dim): sum over chains, for the floor


def _inverse_mass_matrix(moments, threshold, fallback):
    """Average over chains of each chain's variance, once enough draws are in."""
    n = moments.count
    engaged = n >= threshold
    variance = jnp.mean(moments.m2, axis=0) / jnp.maximum(n - 1.0, 1.0)
    imm = jnp.where(engaged, jnp.maximum(variance, bj.EPS_FLOAT), fallback)
    return imm, engaged


def _covariance_block(moments, num_chains):
    """Return the averaged within-chain covariance as a MomentBlock.

    The block's m2 / (count - 1) equals the covariance."""
    dof = num_chains * jnp.maximum(moments.count - 1.0, 1.0)
    return MomentBlock(
        count=dof + 1.0, mean=jnp.zeros(moments.m2.shape[1]), m2=moments.m2_full
    )


def _slow_window_ends(num_steps: int) -> list[int]:
    """Stan's schedule: 15% fast, slow windows doubling from 25 steps, 10% fast."""
    start, end = int(0.15 * num_steps), num_steps - int(0.1 * num_steps)
    ends, width, s = [], 25, start
    while s + width < end:
        nxt = s + width if s + 3 * width <= end else end
        ends.append(nxt)
        s, width = nxt, 2 * width
    return ends


def independent_warmup(
    logdensity_fn: Callable,
    states: hmc.HMCState,
    rng_key: jax.Array,
    num_steps: int,
    max_leapfrog_steps: int,
    initial_step_size: float | jax.Array,
    target_acceptance_rate: float = 0.8,
    initial_inverse_mass_matrix: jax.Array | None = None,
    progress=None,
    progress_offset=0,
    progress_total=None,
):
    """Run a separate Stan-style warmup in each chain.

    Each chain runs HMC with a uniformly jittered number of leapfrog steps up
    to ``max_leapfrog_steps``. It tunes its own step size by dual averaging
    towards ``target_acceptance_rate``, and its own diagonal metric over
    doubling windows, regularised as in Stan. With ``num_steps`` below 33 no
    window fits, and the metric stays at its initial value. The chains are
    vectorised, so in each transition every chain runs as many steps as the
    longest one, at most ``max_leapfrog_steps``.

    When the posterior's scale changes between the tails and the bulk, one
    shared step size cannot serve chains that are still far apart. The chains
    that need the smallest step set it for all, and the rest barely move. A
    metric pooled over chains at that stage is too wide. Here each chain
    adapts to its own region.

    ``states`` are batched HMC states. The caller passes them in, instead of
    this function rebuilding them from positions, so the compiled program
    holds one fewer copy of the gradient. On expensive likelihoods,
    compilation is a large part of the run time.

    Returns ``(states, step_sizes, inverse_mass_matrices, trace)``, with
    per-chain step sizes ``(C,)`` and metrics ``(C, D)``. ``trace`` is laid
    out as for :func:`within_chain_chees_warmup`, with the median step size
    over chains. ``initial_step_size`` and ``initial_inverse_mass_matrix``
    may be per chain, to continue a previous call. ``progress`` is a
    :class:`~numpyro_blackjax._progress.Progress`. It reports step
    ``progress_offset + i`` of ``progress_total`` (default ``num_steps``).
    """
    num_chains, num_dim = states.position.shape
    da_init, da_update, da_final = dual_averaging()
    kernel = hmc.build_kernel()
    ends = _slow_window_ends(num_steps)
    steps = np.arange(num_steps)
    in_slow = (steps >= int(0.15 * num_steps)) & (steps < (ends[-1] if ends else 0))
    is_end = np.isin(steps + 1, ends)

    def one_step(carry, xs):
        states, da, imm, count, mean, m2 = carry
        i, key, slow, end = xs
        step_size = jnp.exp(da.log_x)
        keys = jax.random.split(key, num_chains + 1)
        num_leapfrog = jnp.ceil(
            jax.random.uniform(keys[-1], (num_chains,)) * max_leapfrog_steps
        ).astype(int)
        states, info = jax.vmap(
            lambda k, s, e, m, n: kernel(k, s, logdensity_fn, e, m, n)
        )(keys[:-1], states, step_size, imm, num_leapfrog)
        acceptance = jnp.where(
            jnp.isfinite(info.acceptance_rate), info.acceptance_rate, 0.0
        )
        da = jax.vmap(da_update)(da, target_acceptance_rate - acceptance)
        # per-chain Welford over the current slow window
        x = states.position
        count = count + slow
        delta = x - mean
        mean = jnp.where(slow, mean + delta / jnp.maximum(count, 1.0), mean)
        m2 = jnp.where(slow, m2 + delta * (x - mean), m2)
        # At the end of a slow window, set Stan's regularised metric and
        # restart the window and dual averaging. Stan restarts dual averaging
        # around 10x the current step size.
        n = count
        new_imm = (n / (n + 5.0)) * m2 / jnp.maximum(n - 1.0, 1.0) + 1e-3 * (
            5.0 / (n + 5.0)
        )
        imm = jnp.where(end, new_imm, imm)
        da = jax.tree.map(
            lambda fresh, old: jnp.where(end, fresh, old),
            jax.vmap(da_init)(jnp.exp(da.log_x)),
            da,
        )
        zero = jnp.zeros_like(mean)
        count, mean, m2 = (
            jnp.where(end, 0.0, count),
            jnp.where(end, zero, mean),
            jnp.where(end, zero, m2),
        )
        trace = WarmupTrace(
            _Info(acceptance, info.num_integration_steps),
            _AdaptState(jnp.median(step_size)),
        )
        if progress is not None:
            total = progress_total or num_steps
            progress.steps(
                "ChEES warmup 1",
                progress_offset + i,
                total,
                grow_by=num_steps,
                step_size=jnp.median(step_size),
                accept=jnp.mean(acceptance),
            )
        return (states, da, imm, count, mean, m2), trace

    zeros = jnp.zeros((num_chains, num_dim))
    carry = (
        states,
        jax.vmap(da_init)(
            jnp.broadcast_to(jnp.asarray(initial_step_size, float), (num_chains,))
        ),
        jnp.ones((num_chains, num_dim))
        if initial_inverse_mass_matrix is None
        else jnp.broadcast_to(initial_inverse_mass_matrix, (num_chains, num_dim)),
        jnp.zeros(()),
        zeros,
        zeros,
    )
    (states, da, imm, *_), trace = jax.lax.scan(
        one_step,
        carry,
        (
            jnp.arange(num_steps),
            jax.random.split(rng_key, num_steps),
            jnp.asarray(in_slow),
            jnp.asarray(is_end),
        ),
    )
    return states, jax.vmap(da_final)(da), imm, trace


def unsettled_chains(logdensity, step_sizes, outlier_threshold, stiff_ratio):
    """Flag chains not yet in the bulk.

    A chain is unsettled if it is a log-density outlier, or if its own step
    size is more than ``stiff_ratio`` times below the median. A small step
    size means the chain is still in a region much stiffer than where most
    chains are."""
    from numpyro_blackjax.mcmc._run import outlier_chains

    stiff = step_sizes < jnp.median(step_sizes) / stiff_ratio
    return outlier_chains(logdensity, outlier_threshold) | stiff


def healthy_start(step_sizes, inverse_mass_matrices, flagged):
    """Where the second warmup phase starts after :func:`settle_chains`.

    The median step size and the mean diagonal inverse mass matrix of the
    chains not ``flagged``; a flagged chain changes neither.
    """
    healthy = ~flagged
    step_size = jnp.exp(jnp.nanmedian(jnp.where(healthy, jnp.log(step_sizes), jnp.nan)))
    inverse_mass_matrix = jnp.sum(
        jnp.where(healthy[:, None], inverse_mass_matrices, 0.0), axis=0
    ) / jnp.maximum(healthy.sum(), 1)
    return step_size, inverse_mass_matrix


def settle_chains(
    logdensity_fn: Callable,
    positions: jax.Array,
    rng_key: jax.Array,
    num_steps: int,
    max_extensions: int,
    max_leapfrog_steps: int,
    initial_step_size: float,
    outlier_threshold: float,
    stiff_ratio: float,
    progress=None,
):
    """Run blocks of :func:`independent_warmup` until the chains settle.

    Each block has ``num_steps // 2`` transitions and continues each chain's
    step size and metric. Two blocks always run. Up to ``max_extensions``
    more run while any chain is unsettled, as :func:`unsettled_chains`
    decides. One loop body runs all blocks, so the compiled program holds a
    single copy of this phase's kernel.

    Returns a :class:`SettledChains`."""
    num_chains, num_dim = positions.shape
    block = max(num_steps // 2, 1)
    max_blocks = 2 + max_extensions
    tail = max(block // 2, 1)

    def cond(carry):
        i, states, steps = carry[:3]
        unsettled = unsettled_chains(
            states.logdensity, steps, outlier_threshold, stiff_ratio
        )
        return (i < 2) | ((i < max_blocks) & unsettled.any())

    def body(carry):
        i, states, steps, imms, grads, _, acc_trace, step_trace = carry
        states, steps, imms, tr = independent_warmup(
            logdensity_fn,
            states,
            jax.random.fold_in(rng_key, i),
            block,
            max_leapfrog_steps,
            steps,
            initial_inverse_mass_matrix=imms,
            progress=progress,
            progress_offset=i * block,
            progress_total=2 * block,
        )
        acceptance = tr.info.acceptance_rate
        acc_trace = jax.lax.dynamic_update_slice(
            acc_trace, jnp.mean(acceptance, 1), (i * block,)
        )
        step_trace = jax.lax.dynamic_update_slice(
            step_trace, tr.adaptation_state.step_size, (i * block,)
        )
        grads = grads + jnp.sum(tr.info.num_integration_steps, 0)
        return (
            i + 1,
            states,
            steps,
            imms,
            grads,
            jnp.mean(acceptance[-tail:], 0),
            acc_trace,
            step_trace,
        )

    nan_trace = jnp.full((max_blocks * block,), jnp.nan)
    carry = (
        0,
        jax.vmap(lambda p: hmc.init(p, logdensity_fn))(positions),
        jnp.full((num_chains,), float(initial_step_size)),
        jnp.ones((num_chains, num_dim)),
        jnp.zeros(num_chains),
        jnp.zeros(num_chains),
        nan_trace,
        nan_trace,
    )
    i, states, steps, imms, grads, last_acc, acc_trace, step_trace = jax.lax.while_loop(
        cond, body, carry
    )
    return SettledChains(
        states, steps, imms, i - 2, grads, last_acc, acc_trace, step_trace
    )


def within_chain_chees_warmup(
    logdensity_fn: Callable,
    num_chains: int,
    *,
    jitter_amount: float = 1.0,
    target_acceptance_rate: float = bj.OPTIMAL_TARGET_ACCEPTANCE_RATE,
    decay_rate: float = 0.5,
    max_leapfrog_steps: int = 1000,
    mass_matrix_window_fraction: float = 0.5,
    length_floor: bool = True,
    initial_inverse_mass_matrix: jax.Array | None = None,
):
    """Replacement for Blackjax's ``chees_adaptation`` with a diagonal metric.

    The diagonal inverse mass matrix is each chain's variance about its own
    mean, averaged over chains, over the steps after the first
    ``mass_matrix_window_fraction`` of the warmup. Until each chain has at
    least ``MIN_DRAWS_PER_CHAIN`` draws in the window, and the chains together
    reach Blackjax's engagement threshold, the metric is
    ``initial_inverse_mass_matrix``, or the identity if that is None.
    ``length_floor`` applies Blackjax's trajectory-length floor, computed from
    the averaged within-chain covariance.

    Returns a Blackjax ``AdaptationAlgorithm`` whose ``run(rng_key, positions,
    step_size, optim, num_steps, *, max_sampling_steps=1000, initial_states=None,
    progress=None)`` returns ``((states, parameters), trace)``. ``trace`` has
    ``trace.info.acceptance_rate``, ``trace.info.num_integration_steps`` and
    ``trace.adaptation_state.step_size``, per step. Positions are flat
    ``(num_chains, num_dim)`` arrays. ``initial_states`` reuses the log
    density and gradient of existing states. ``progress`` is a
    :class:`~numpyro_blackjax._progress.Progress`.
    """

    def run(
        rng_key,
        positions,
        step_size,
        optim,
        num_steps,
        *,
        max_sampling_steps=1000,
        initial_states=None,
        progress=None,
    ):
        num_dim = positions.shape[1]
        fallback = (
            jnp.ones(num_dim)
            if initial_inverse_mass_matrix is None
            else jnp.asarray(initial_inverse_mass_matrix)
        )
        next_random_arg_fn = lambda i: i + 1
        max_bits = np.ceil(np.log2(num_steps + max_sampling_steps))

        def jitter_gn(i):
            return dynamic_hmc.halton_sequence(i, max_bits) * jitter_amount + (
                1.0 - jitter_amount
            )

        def integration_steps_fn(random_generator_arg, num_leapfrog_steps):
            return jnp.asarray(
                jnp.ceil(jitter_gn(random_generator_arg) * num_leapfrog_steps),
                dtype=int,
            )

        step_fn = dynamic_hmc.build_kernel(
            next_random_arg_fn=next_random_arg_fn,
            integration_steps_fn=integration_steps_fn,
        )
        init, update = bj.base(
            jitter_gn,
            next_random_arg_fn,
            optim,
            target_acceptance_rate,
            decay_rate,
            max_leapfrog_steps,
        )
        window_start = int(mass_matrix_window_fraction * num_steps)
        # Blackjax's pooled threshold, counted over chains, and at least
        # MIN_DRAWS_PER_CHAIN draws per chain.
        threshold = max(
            MIN_DRAWS_PER_CHAIN,
            int(np.ceil(mass_matrix_engagement_threshold(num_dim) / num_chains)) + 1,
        )
        in_window = jnp.arange(num_steps) >= window_start
        recompute = (jnp.arange(num_steps) % LENGTH_FLOOR_RECOMPUTE_INTERVAL) == 0

        def accumulate(moments, x):
            n = moments.count + 1.0
            delta = x - moments.mean
            mean = moments.mean + delta / n
            delta2 = x - mean
            m2_full = moments.m2_full
            if length_floor:
                m2_full = m2_full + delta.T @ delta2
            return _Moments(n, mean, moments.m2 + delta * delta2, m2_full)

        def one_step(carry, xs):
            i, key, window, do_recompute = xs
            states, adaptation_state, moments, eig_state = carry
            imm, engaged = _inverse_mass_matrix(moments, threshold, fallback)
            length = adaptation_state.trajectory_length
            if length_floor:
                length, _ = apply_length_floor(
                    length,
                    eig_state.lambda_max,
                    engaged,
                    True,
                    max_leapfrog_steps,
                    adaptation_state.step_size,
                )
            step = partial(
                step_fn,
                logdensity_fn=logdensity_fn,
                step_size=adaptation_state.step_size,
                inverse_mass_matrix=imm,
                integration_steps_params=(length / adaptation_state.step_size,),
            )
            new_states, info = jax.vmap(step)(jax.random.split(key, num_chains), states)
            new_adaptation_state = update(
                adaptation_state,
                info.proposal.position,
                info.proposal.momentum,
                states.position,
                info.acceptance_rate,
                info.is_divergent,
                imm,
            )
            new_moments = jax.lax.cond(
                window,
                lambda m: accumulate(m, new_states.position),
                lambda m: m,
                moments,
            )
            if length_floor:
                eig_state = jax.lax.cond(
                    window & do_recompute & (new_moments.count >= threshold),
                    lambda es: recompute_eig_state(
                        _covariance_block(new_moments, num_chains), imm, es
                    ),
                    lambda es: es,
                    eig_state,
                )
            trace = WarmupTrace(
                _Info(info.acceptance_rate, info.num_integration_steps),
                _AdaptState(new_adaptation_state.step_size),
            )
            if progress is not None:
                progress.steps(
                    "ChEES warmup 2",
                    i,
                    num_steps,
                    step_size=new_adaptation_state.step_size,
                    accept=jnp.mean(info.acceptance_rate),
                )
            return (new_states, new_adaptation_state, new_moments, eig_state), trace

        if initial_states is None:
            states = jax.vmap(lambda p: dynamic_hmc.init(p, logdensity_fn, 0))(
                positions
            )
        else:  # reuse the log density and gradient, with no extra copy of the gradient
            states = dynamic_hmc.DynamicHMCState(
                initial_states.position,
                initial_states.logdensity,
                initial_states.logdensity_grad,
                jnp.zeros(positions.shape[0], int),
            )
        moments = _Moments(
            jnp.zeros(()),
            jnp.zeros((num_chains, num_dim)),
            jnp.zeros((num_chains, num_dim)),
            jnp.zeros((num_dim, num_dim)) if length_floor else None,
        )
        eig_state = eig_state_init(num_dim) if length_floor else None
        (states, adaptation_state, moments, eig_state), trace = jax.lax.scan(
            one_step,
            (states, init(0, step_size), moments, eig_state),
            (
                jnp.arange(num_steps),
                jax.random.split(rng_key, num_steps),
                in_window,
                recompute,
            ),
        )

        imm, engaged = _inverse_mass_matrix(moments, threshold, fallback)
        step_size_ma = jnp.exp(adaptation_state.log_step_size_moving_average)
        length_ma = jnp.exp(adaptation_state.log_trajectory_length_moving_average)
        if length_floor:
            final_eig = recompute_eig_state(
                _covariance_block(moments, num_chains),
                imm,
                eig_state,
                num_iterations=LENGTH_FLOOR_FINAL_POWER_ITERATIONS,
            )
            length_ma, _ = apply_length_floor(
                length_ma,
                final_eig.lambda_max,
                engaged,
                True,
                max_leapfrog_steps,
                step_size_ma,
            )
        parameters = {
            "step_size": step_size_ma,
            "inverse_mass_matrix": imm,
            "next_random_arg_fn": next_random_arg_fn,
            "integration_steps_fn": integration_steps_fn,
            "integration_steps_params": (length_ma / step_size_ma,),
        }
        return (states, parameters), trace

    return AdaptationAlgorithm(run)
