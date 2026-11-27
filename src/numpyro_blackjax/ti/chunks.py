"""Run a thermodynamic-integration sweep in chunks, and resume it.

:meth:`ThermodynamicIntegration.run` is :func:`init_sweep`, one call of the
``step`` that :meth:`~ThermodynamicIntegration.sweep_fn` returns over every
step, and :func:`finish_sweep`. Calling ``step`` several times instead, with
any chunk sizes, gives the same result bit for bit. The
:class:`~numpyro_blackjax.ti.sweep.SweepState` between chunks is a NamedTuple
of arrays that holds the ladder and the tuning; it can be pickled to resume
the sweep in another process. The model arguments are not in it: ``step``
holds them, and :func:`init_sweep` and :func:`finish_sweep` take the same ones.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from numpyro_blackjax.model import ModelCall
from numpyro_blackjax.results import TIResult, Tuning
from numpyro_blackjax.ti import estimators
from numpyro_blackjax.ti.sweep import SweepState, new_state, record_last

__all__ = ["SweepState", "finish_sweep", "init_sweep"]


def init_sweep(
    sampler, rng_key: jax.Array, *model_args, tuning: Tuning, **model_kwargs
) -> SweepState:
    """The state before the first step of ``sampler``'s sweep.

    The keys come from ``rng_key`` as in
    :meth:`~numpyro_blackjax.ThermodynamicIntegration.run`, so the finished
    sweep equals ``run(rng_key, ..., tuning=tuning)``. The model is compiled
    to check ``tuning``; raises ``ValueError`` if it was made for another
    number of chains or another model.
    """
    compiled = sampler._compile(model_args, model_kwargs)
    return start(sampler, rng_key, tuning, compiled.dim)


def start(sampler, rng_key, tuning, dim) -> SweepState:
    """:func:`init_sweep` for a model of dimension ``dim``."""
    m = sampler.num_chains // 2
    for positions in (tuning.positions_beta0, tuning.positions_beta1):
        if positions.shape != (m, dim):
            raise ValueError(
                f"The tuning has states of shape {positions.shape}; this sampler "
                f"needs ({m}, {dim})."
            )
    _, sweep_key, bootstrap_key = jax.random.split(rng_key, 3)
    keep_trace = sampler.store_trace or sampler._error_method() == "batches"
    return new_state(sampler.betas, tuning, sweep_key, keep_trace, bootstrap_key)


def finish_sweep(sampler, state: SweepState, *model_args, **model_kwargs) -> TIResult:
    """Record the last draws and compute the estimates of a finished sweep.

    Compiles the model once more, for its last evaluation of :math:`\\Delta`
    and to map the final positions back to sites. Raises ``ValueError`` if the
    sweep has steps left, or if :math:`\\Delta` was not finite at any rung
    (naming the rungs).
    """
    compiled = sampler._compile(model_args, model_kwargs)
    return finish(sampler, state, compiled, model_args, model_kwargs)


def finish(sampler, state, compiled, model_args, model_kwargs, tuning=None) -> TIResult:
    """:func:`finish_sweep` with the model compiled; ``tuning`` replaces the
    state's copy in the result."""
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
    method = sampler._error_method()
    sums = state.ti_sum.reshape(2, m)
    log_weights = state.log_weight.reshape(2, m)
    errors = None
    if method == "batches":
        errors = tuple(
            estimators.batches_error(betas, state.trace_delta[d], sampler.num_groups)
            for d in range(2)
        )
    ti = estimators.ti_estimate(sums[0], sums[1], method, errors=errors)
    gap = (jnp.mean(sums[1]) - jnp.mean(sums[0]), 2.0 * ti[1], method)
    estimates = {
        "ti": ti,
        "ais": estimators.ais_estimate(log_weights[0], state.bootstrap_key),
        "bar": estimators.bar_estimate(log_weights[0], log_weights[1]),
    }
    _, unravel = ravel_pytree(compiled.prototype)
    trace = None
    if sampler.store_trace:
        trace = {"delta": state.trace_delta, "acceptance": state.trace_acceptance}
    return TIResult(
        betas=betas,
        estimates=estimates,
        log_Z=ti[0],
        log_Z_err=ti[1],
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
        model_call=ModelCall(sampler.model, model_args, model_kwargs),
    )
