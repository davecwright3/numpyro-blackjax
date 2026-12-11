"""Start and finish a thermodynamic-integration sweep.

:meth:`~numpyro_blackjax.ThermodynamicIntegration.run` is :func:`start`, one call of
the ``step`` that :meth:`~numpyro_blackjax.ThermodynamicIntegration.sweep_fn`
returns over every step, and :func:`finish`. The sampler's ``init_sweep`` and
``finish_sweep`` methods call them for a sweep run in chunks.
"""

from __future__ import annotations

import functools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from numpyro_blackjax.model import ModelCall
from numpyro_blackjax.results import TIResult, Tuning
from numpyro_blackjax.ti import estimators
from numpyro_blackjax.ti.sweep import SweepState, new_state, record_last

__all__ = ["finish", "start"]

LOW_ACCEPTANCE = 0.1
"""A rung whose mean acceptance over a direction's chains is below this warns."""


def start(betas, num_chains, keep_trace, rng_key, tuning: Tuning, dim) -> SweepState:
    """The state before the first step, for a model of dimension ``dim``.

    Raises ``ValueError`` if ``tuning`` was made for another number of chains or
    another model.
    """
    m = num_chains // 2
    for positions in (tuning.positions_beta0, tuning.positions_beta1):
        if positions.shape != (m, dim):
            raise ValueError(
                f"The tuning has states of shape {positions.shape}; this sampler "
                f"needs ({m}, {dim})."
            )
    _, sweep_key, bootstrap_key = jax.random.split(rng_key, 3)
    return new_state(betas, tuning, sweep_key, keep_trace, bootstrap_key)


def finish(
    state: SweepState, compiled, model_call: ModelCall, tuning: Tuning | None = None
) -> TIResult:
    """Record the last draws and compute the estimates of a finished sweep.

    ``tuning`` replaces the state's copy in the result. Raises ``ValueError`` if
    the sweep has steps left, or if :math:`\\Delta` was not finite at any rung
    (naming the rungs).
    """
    betas = state.betas
    n = betas.shape[0]
    if int(state.step) != n:
        raise ValueError(
            f"The sweep is at step {int(state.step)} of {n}; run the step function "
            "from sweep_fn to the end before finish_sweep."
        )
    state = jax.jit(functools.partial(record_last, compiled))(state)
    nonfinite = np.flatnonzero(np.asarray(state.num_nonfinite).sum(0))
    if nonfinite.size:
        shown = nonfinite[:10].tolist()
        more = "" if nonfinite.size <= 10 else f" and {nonfinite.size - 10} more"
        raise ValueError(
            f"Delta (the log likelihood, or the difference of log joints) was not "
            f"finite at rungs {shown}{more}, beta = "
            f"{np.asarray(betas)[nonfinite[:10]].tolist()}. Every estimate "
            "would be meaningless: the model must be finite wherever the "
            "reference (or prior) has mass."
        )
    tuning = state.tuning if tuning is None else tuning
    m = state.position.shape[0] // 2
    _warn_low_acceptance(np.asarray(state.acceptance), np.asarray(betas), m)
    sums = state.ti_sum.reshape(2, m)
    log_weights = state.log_weight.reshape(2, m)
    ti = estimators.ti_estimate(sums[0], sums[1])
    ti_error_method = "chains"
    if m == 1:  # with one chain, delta_mean is the chain's Delta
        errors = estimators.groups_error(betas, state.delta_mean)
        ti = (ti[0], 0.5 * jnp.sqrt(jnp.sum(errors**2)))
        ti_error_method = "groups"
    gap = (jnp.mean(sums[1]) - jnp.mean(sums[0]), 2.0 * ti[1])
    estimates = {
        "ti": ti,
        "ais": estimators.ais_estimate(log_weights[0], state.bootstrap_key),
        "bar": estimators.bar_estimate(log_weights[0], log_weights[1]),
    }
    _, unravel = ravel_pytree(compiled.prototype)
    trace = None
    if state.trace_delta is not None:
        trace = {"delta": state.trace_delta, "acceptance": state.trace_acceptance}
    return TIResult(
        betas=betas,
        estimates=estimates,
        log_Z=ti[0],
        log_Z_err=ti[1],
        ti_error_method=ti_error_method,
        gap=gap,
        delta_mean=state.delta_mean,
        delta_var=state.delta_var,
        ti_sums=sums,
        ais_log_weights=log_weights,
        acceptance_rate=state.acceptance,
        num_divergent=state.num_divergent,
        num_nonfinite=state.num_nonfinite,
        tuning=tuning,
        num_gradients=tuning.num_gradients + state.num_gradients,
        final_positions=jax.vmap(unravel)(state.position),
        trace=trace,
        model_call=model_call,
    )


def _warn_low_acceptance(acceptance, betas, chains_per_direction) -> None:
    """Warn once if any rung's mean acceptance is below ``LOW_ACCEPTANCE``.

    ``acceptance`` has shape (2, n): direction (up, down) by rung.
    """
    parts = []
    for direction, name in enumerate(("upward", "downward")):
        low = np.flatnonzero(acceptance[direction] < LOW_ACCEPTANCE)
        if low.size:
            parts.append(
                f"{name}: {low.size} rungs between beta = {betas[low[0]]:.4g} and "
                f"{betas[low[-1]]:.4g}, lowest {acceptance[direction, low].min():.2f}"
            )
    if parts:
        warnings.warn(
            f"ThermodynamicIntegration: mean HMC acceptance fell below "
            f"{LOW_ACCEPTANCE} at some rungs ({'; '.join(parts)}), with "
            f"{chains_per_direction} chains per direction. Chains that stop "
            "accepting freeze and can bias the estimates. Add pilots in that "
            "beta range (pilot_betas).",
            RuntimeWarning,
            stacklevel=4,
        )
