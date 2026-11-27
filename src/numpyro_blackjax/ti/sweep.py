r"""The thermodynamic-integration sweep: one HMC transition per rung.

Half the chains go up the ladder and half go down, in one ``vmap``. At step
``k`` the upward chains are at :math:`\beta_k` and the downward chains at
:math:`\beta_{n-1-k}`. Chains ``0 .. m-1`` go up and ``m .. 2m-1`` go down.

Each step first evaluates the log density and its gradient at the chain's new
:math:`\beta`, with respect to the position *and* :math:`\beta`. Since the
target is linear in :math:`\beta`, the derivative in :math:`\beta` is
:math:`\Delta` at the current position, which is the position the previous
transition produced. So :math:`\Delta` of the draw at rung ``r`` is recorded
at the next step, and :func:`record_last` makes one more evaluation for the
last draws. The whole sweep costs one gradient per step plus the leapfrog
steps, plus one at the end.

The sweep runs as :func:`new_state`, :func:`advance` and :func:`record_last`
on a :class:`SweepState` of plain arrays, which holds the ladder and tuning
too, so it can be pickled between chunks. Splitting the steps among
:func:`advance` calls does not change the result: the key of step ``k`` is
``fold_in(key, k)``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc import dynamic_hmc, hmc
from jax.flatten_util import ravel_pytree

from numpyro_blackjax.model import CompiledModel, sanitise_floor
from numpyro_blackjax.results import Tuning
from numpyro_blackjax.ti.estimators import trapezoid_weights

__all__ = [
    "SweepState",
    "advance",
    "interpolate_settings",
    "new_state",
    "record_last",
    "run_sweep",
]

UP, DOWN = 0, 1


class SweepState(NamedTuple):
    """Everything a sweep carries between steps; a pytree of arrays.

    It can be pickled, and it holds the ladder and the tuning, so a sweep can
    stop after any step and resume elsewhere, given the same model arguments.
    Per-rung buffers have shape ``(2, num_rungs)``, indexed ``[direction,
    rung]`` with direction 0 up and 1 down, and are filled as rungs are
    visited. ``trace_delta`` and ``trace_acceptance`` have shape ``(2,
    chains_per_direction, num_rungs)``, or are None when not kept.
    """

    step: jax.Array  # next step index, 0 .. num_rungs
    key: jax.Array
    position: jax.Array  # (num_chains, dim), flat
    ti_sum: jax.Array  # (num_chains,) trapezoid sum of Delta so far
    log_weight: jax.Array  # (num_chains,) AIS log weight so far
    delta_mean: jax.Array  # (2, n) mean of Delta over the direction's chains
    delta_var: jax.Array  # (2, n) variance over chains (ddof 0)
    num_nonfinite: jax.Array  # (2, n) Delta at the sanitise floor
    acceptance: jax.Array  # (2, n) mean acceptance of the transition at the rung
    num_divergent: jax.Array  # (2, n)
    num_gradients: jax.Array  # scalar, summed over chains
    trace_delta: jax.Array | None
    trace_acceptance: jax.Array | None
    betas: jax.Array  # (n,) the ladder
    tuning: Tuning
    bootstrap_key: jax.Array  # for the AIS error, used when the sweep finishes


def _interp(beta, pilots, values):
    """Linear interpolation of ``log(values)`` in beta, then exponentiated."""
    return jnp.exp(jnp.interp(beta, pilots, jnp.log(values)))


def interpolate_settings(tuning: Tuning, beta):
    """Step size, diagonal inverse mass and trajectory length at ``beta``.

    Each is interpolated linearly in beta on a log scale between the pilots,
    so it equals the pilot value at a pilot beta and lies between neighbors.
    """
    betas = tuning.betas
    step = _interp(beta, betas, tuning.step_size)
    imm = jax.vmap(lambda v: _interp(beta, betas, v), in_axes=1)(
        tuning.inverse_mass_matrix
    )
    length = _interp(beta, betas, tuning.trajectory_length)
    return step, imm, length


def _weights(betas):
    """Trapezoid weights and the AIS increments' weights of each direction."""
    gaps = jnp.diff(betas)
    zero = jnp.zeros((1,), betas.dtype)
    ais_up = jnp.concatenate([gaps, zero])  # rung r -> (beta_{r+1} - beta_r)
    ais_down = -jnp.concatenate([zero, gaps])  # rung r -> -(beta_r - beta_{r-1})
    return trapezoid_weights(betas), ais_up, ais_down


def _rung(step, num_rungs, direction):
    return jnp.where(direction == UP, step, num_rungs - 1 - step)


def _density(compiled: CompiledModel, unravel):
    def logdensity(x, beta):
        return compiled.tempered_logdensity_fn(unravel(x), beta)

    return logdensity


def new_state(
    betas: jax.Array,
    tuning: Tuning,
    rng_key: jax.Array,
    keep_trace: bool = False,
    bootstrap_key: jax.Array | None = None,
) -> SweepState:
    """The state before step 0: upward chains at the pilot's beta=0 states."""
    position = jnp.concatenate([tuning.positions_beta0, tuning.positions_beta1])
    num_chains, n = position.shape[0], betas.shape[0]
    m = num_chains // 2
    dtype = position.dtype
    zeros = jnp.zeros((2, n), dtype)
    counts = jnp.zeros((2, n), jnp.int32)
    trace = jnp.zeros((2, m, n), dtype) if keep_trace else None
    return SweepState(
        step=jnp.zeros((), jnp.int32),
        key=rng_key,
        position=position,
        ti_sum=jnp.zeros(num_chains, dtype),
        log_weight=jnp.zeros(num_chains, dtype),
        delta_mean=zeros,
        delta_var=zeros,
        num_nonfinite=counts,
        acceptance=zeros,
        num_divergent=counts,
        num_gradients=jnp.zeros((), dtype),
        trace_delta=trace,
        trace_acceptance=trace,
        betas=betas,
        tuning=tuning,
        bootstrap_key=rng_key if bootstrap_key is None else bootstrap_key,
    )


def _record_delta(state: SweepState, delta, rungs, weights, floor) -> SweepState:
    """Write Delta of the draws at ``rungs`` (one rung per direction)."""
    ti_w, ais_up, ais_down = weights
    m = delta.shape[0] // 2
    per_dir = delta.reshape(2, m)
    rows = jnp.arange(2)
    state = state._replace(
        delta_mean=state.delta_mean.at[rows, rungs].set(per_dir.mean(1)),
        delta_var=state.delta_var.at[rows, rungs].set(per_dir.var(1)),
        num_nonfinite=state.num_nonfinite.at[rows, rungs].set(
            jnp.sum(per_dir <= floor, axis=1).astype(jnp.int32)
        ),
        ti_sum=state.ti_sum + jnp.repeat(ti_w[rungs], m) * delta,
        log_weight=state.log_weight
        + jnp.concatenate(
            [ais_up[rungs[UP]] * per_dir[UP], ais_down[rungs[DOWN]] * per_dir[DOWN]]
        ),
    )
    if state.trace_delta is not None:
        state = state._replace(
            trace_delta=state.trace_delta.at[rows, :, rungs].set(per_dir)
        )
    return state


def advance(
    compiled: CompiledModel,
    state: SweepState,
    num_steps,
    *,
    jitter_amount: float = 1.0,
    max_leapfrog_steps: int = 1000,
    chain_batch_size: int | None = None,
) -> SweepState:
    """Run up to ``num_steps`` steps from ``state.step``, stopping at the last rung.

    ``num_steps`` may be traced, so one compiled program serves every chunk size.
    """
    betas, tuning = state.betas, state.tuning
    n = betas.shape[0]
    num_chains = state.position.shape[0]
    m = num_chains // 2
    _, unravel = ravel_pytree(compiled.prototype)
    logdensity = _density(compiled, unravel)
    value_and_grads = jax.value_and_grad(logdensity, argnums=(0, 1))
    kernel = hmc.build_kernel()
    weights = _weights(betas)
    floor = sanitise_floor(state.position.dtype)
    max_bits = int(np.ceil(np.log2(n + 1))) + 1
    directions = jnp.repeat(jnp.arange(2), m)

    def one_chain(args):
        key, x, beta, step_size, imm, num_leapfrog = args
        value, (grad, delta) = value_and_grads(x, beta)
        chain = hmc.HMCState(x, value, grad)
        new, info = kernel(
            key, chain, lambda z: logdensity(z, beta), step_size, imm, num_leapfrog
        )
        return new.position, delta, info.acceptance_rate, info.is_divergent

    def body(_, state):
        k = state.step
        rungs = jnp.stack([_rung(k, n, UP), _rung(k, n, DOWN)])
        beta2 = betas[rungs]
        step2, imm2, length2 = jax.vmap(lambda b: interpolate_settings(tuning, b))(
            beta2
        )
        jitter = dynamic_hmc.halton_sequence(k, max_bits) * jitter_amount + (
            1.0 - jitter_amount
        )
        num_leapfrog = jnp.clip(
            jnp.ceil(jitter * jnp.max(length2 / step2)), 1, max_leapfrog_steps
        ).astype(jnp.int32)
        keys = jax.random.split(jax.random.fold_in(state.key, k), num_chains)
        args = (
            keys,
            state.position,
            beta2[directions],
            step2[directions],
            imm2[directions],
            jnp.full(num_chains, num_leapfrog),
        )
        if chain_batch_size is None:
            position, delta, accept, divergent = jax.vmap(one_chain)(args)
        else:
            position, delta, accept, divergent = jax.lax.map(
                one_chain, args, batch_size=chain_batch_size
            )
        # delta is Delta of the draws the previous step left, at the previous rungs
        previous = jnp.stack([_rung(k - 1, n, UP), _rung(k - 1, n, DOWN)])
        state = jax.lax.cond(
            k > 0,
            lambda s: _record_delta(s, delta, previous, weights, floor),
            lambda s: s,
            state,
        )
        accept2 = accept.reshape(2, m)
        rows = jnp.arange(2)
        state = state._replace(
            step=k + 1,
            position=position,
            acceptance=state.acceptance.at[rows, rungs].set(accept2.mean(1)),
            num_divergent=state.num_divergent.at[rows, rungs].set(
                divergent.reshape(2, m).sum(1).astype(jnp.int32)
            ),
            num_gradients=state.num_gradients + num_chains * (1 + num_leapfrog),
        )
        if state.trace_acceptance is not None:
            state = state._replace(
                trace_acceptance=state.trace_acceptance.at[rows, :, rungs].set(accept2)
            )
        return state

    num_steps = jnp.clip(num_steps, 0, n - state.step)
    return jax.lax.fori_loop(0, num_steps, body, state)


def record_last(compiled: CompiledModel, state: SweepState) -> SweepState:
    """Record Delta of the last draws (one more evaluation per chain).

    Call it once, after the last step."""
    betas = state.betas
    n = betas.shape[0]
    m = state.position.shape[0] // 2
    _, unravel = ravel_pytree(compiled.prototype)
    logdensity = _density(compiled, unravel)
    last = jnp.stack([_rung(n - 1, n, UP), _rung(n - 1, n, DOWN)])
    beta = betas[last][jnp.repeat(jnp.arange(2), m)]
    delta = jax.vmap(jax.grad(logdensity, argnums=1))(state.position, beta)
    state = _record_delta(
        state, delta, last, _weights(betas), sanitise_floor(state.position.dtype)
    )
    return state._replace(num_gradients=state.num_gradients + state.position.shape[0])


def run_sweep(
    compiled: CompiledModel,
    betas: jax.Array,
    tuning: Tuning,
    rng_key: jax.Array,
    *,
    keep_trace: bool = False,
    jitter_amount: float = 1.0,
    max_leapfrog_steps: int = 1000,
    chain_batch_size: int | None = None,
) -> SweepState:
    """The whole sweep, compiled once. ``betas`` is not checked here, so a test
    can hold every rung at one beta."""

    @jax.jit
    def run(betas, tuning, rng_key):
        state = new_state(betas, tuning, rng_key, keep_trace)
        state = advance(
            compiled,
            state,
            betas.shape[0],
            jitter_amount=jitter_amount,
            max_leapfrog_steps=max_leapfrog_steps,
            chain_batch_size=chain_batch_size,
        )
        return record_last(compiled, state)

    return run(betas, tuning, rng_key)
