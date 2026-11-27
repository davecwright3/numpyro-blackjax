"""Thermodynamic integration with forward and backward sweeps (Malnati et al.)."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from numpyro_blackjax.geometry import ravel_particles
from numpyro_blackjax.mcmc._chees_warmup import (
    settle_chains,
    within_chain_chees_warmup,
)
from numpyro_blackjax.mcmc._run import outlier_chains, starting_positions
from numpyro_blackjax.mcmc.chees import STIFF_RATIO, ChEES
from numpyro_blackjax.model import ModelCall, compile_model, compile_path
from numpyro_blackjax.results import TIResult, Tuning
from numpyro_blackjax.ti import estimators
from numpyro_blackjax.ti.ladders import check_ladder
from numpyro_blackjax.ti.sweep import run_sweep

__all__ = ["ThermodynamicIntegration"]

TI_ERRORS = ("auto", "chains", "batches")
# With fewer chains per direction, ti_error="auto" uses "batches".
MIN_CHAINS_FOR_CHAINS_ERROR = 8

# The pilots are ChEES warmups with ChEES's defaults, read from its signature
# so that they stay one source of truth.
_CHEES = {
    name: p.default
    for name, p in inspect.signature(ChEES.__init__).parameters.items()
    if p.default is not inspect.Parameter.empty
}


def pilot_start(logdensity, step_sizes, inverse_mass_matrices):
    """Where a pilot's second warmup phase starts, as ChEES starts it.

    Chains that :func:`~numpyro_blackjax.mcmc._run.outlier_chains` flags (log
    density far below the others', or not finite) are left out. Returns the
    median step size and mean diagonal inverse mass matrix of the other
    chains, and the number flagged.
    """
    flagged = outlier_chains(logdensity, _CHEES["outlier_threshold"])
    healthy = ~flagged
    step = jnp.exp(jnp.nanmedian(jnp.where(healthy, jnp.log(step_sizes), jnp.nan)))
    imm = jnp.sum(
        jnp.where(healthy[:, None], inverse_mass_matrices, 0.0), axis=0
    ) / jnp.maximum(healthy.sum(), 1)
    return step, imm, flagged.sum()


class ThermodynamicIntegration:
    r"""Thermodynamic integration on a dense, fixed ladder (Malnati et al. 2026).

    Estimates :math:`\log Z` of a NumPyro model (prior to posterior) or, with a
    ``reference`` model, the log Bayes factor :math:`\log(Z / Z_{\text{ref}})`
    (reference posterior to the model's posterior, along
    :func:`~numpyro_blackjax.model.compile_path`). The integrand
    :math:`\Delta(x)` is the log likelihood, or the difference of the two log
    joints on a model switch, and the target at :math:`\beta` is
    ``tempered_logdensity_fn(x, beta)`` with :math:`\beta` traced, so the model
    compiles once per run.

    The method (Malnati, Kralj & Olum, arXiv 2610.24354):

    1. **Pilots** (:meth:`tune`). ChEES warmups, with ChEES's defaults, at a
       few fixed :math:`\beta` values from 0 to 1, each with
       ``num_chains // 2`` chains. They run in order, each from the previous
       one's final states; the first starts from ``init``. Each pilot tunes a
       step size, a diagonal inverse mass matrix and a trajectory length.
    2. **Sweep** (:meth:`run`). Half the chains go up the ladder from the
       :math:`\beta=0` pilot's states and half go down from the
       :math:`\beta=1` pilot's, one HMC transition per rung. Each chain's
       settings are interpolated linearly in :math:`\beta` on a log scale
       between pilots. All chains take the same, jittered number of leapfrog
       steps: the larger direction's trajectory length over step size. Moving
       to a new :math:`\beta` recomputes the log density and gradient; with
       the settings frozen, each transition leaves :math:`\pi_\beta`
       invariant. :math:`\Delta` is recorded after each transition.
    3. **Estimates.** ``ti``: the mean of the upward and downward per-chain
       trapezoid integrals of :math:`\Delta`, reported as ``log_Z``. ``ais``:
       annealed importance sampling from the upward chains' log weights. ``bar``:
       Bennett's acceptance ratio on both directions' log weights. ``gap``:
       downward minus upward TI. A gap many errors wide means the chains lag
       behind :math:`\beta` ("thermic lag"); use more rungs.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites.
    reference
        A NumPyro model to integrate *from*: the run estimates
        ``log(Z_model / Z_reference)``. Their latent sites may differ: the
        path runs over the union of the sites (see
        :func:`~numpyro_blackjax.model.compile_path`). Needs ``init``: draws
        from the reference posterior.
    num_chains
        All chains, even and at least 2: half go up and half go down. One per
        direction is the paper's setup.
    ladder
        A number of rungs (evenly spaced), or an array such as
        :func:`ladder_linear`, :func:`ladder_power` or :func:`ladder_sigmoid`
        give: strictly increasing from 0 to 1.
    reference_args, reference_kwargs
        Arguments for the reference model; they default to the model's.
    ti_error
        How the ``ti`` error is found:

        - ``"chains"``: from the scatter of the per-chain integrals; needs
          several chains per direction.
        - ``"batches"``: from each direction's trace along the ladder (after
          the paper's Sec. 5; see
          :func:`~numpyro_blackjax.ti.estimators.batches_error`).
          It keeps :math:`\Delta` of every chain at every rung. The
          ``num_groups`` groups must be much longer than the autocorrelation
          time along the ladder.

          With one chain per direction it does not capture lag bias: the
          chains trail behind :math:`\beta`, and the upward and downward lags
          need not cancel. On a 20-D Gaussian with 20000 rungs, over 16 seeds,
          the error was 0.70 of the actual scatter. Check ``result.gap``; if
          it is many errors wide, use more rungs or more chains.
        - ``"auto"`` (default): ``"chains"`` with at least 8 chains per
          direction, otherwise ``"batches"``.
    num_groups
        Groups of consecutive rungs for ``"batches"``; 10, as in the paper.
    store_trace
        Keep :math:`\Delta` and the acceptance of every chain at every rung in
        ``result.trace``.
    chain_batch_size
        Advance this many chains at a time, in sequence, to bound memory. None
        (default) advances all at once.
    pilot_betas
        Number of evenly spaced pilots (default 5, at least 2), or an array of
        pilot :math:`\beta` values from 0 to 1.
    pilot_num_warmup
        Warmup transitions per pilot; ChEES's default ``num_warmup`` (1000).
        The best length is still to be measured.
    jitter_amount
        Fraction of the leapfrog count that is jittered, in pilots and sweep.
    max_leapfrog_steps
        Upper bound on leapfrog steps per transition.

    Raises
    ------
    ValueError
        For a ``num_chains``, ``ladder``, ``ti_error`` or ``pilot_betas``
        outside those described.
    """

    def __init__(
        self,
        model: Callable,
        reference: Callable | None = None,
        *,
        num_chains: int,
        ladder: Any,
        reference_args: tuple | None = None,
        reference_kwargs: dict | None = None,
        ti_error: str = "auto",
        num_groups: int = 10,
        store_trace: bool = False,
        chain_batch_size: int | None = None,
        pilot_betas: Any = 5,
        pilot_num_warmup: int = _CHEES["num_warmup"],
        jitter_amount: float = _CHEES["jitter_amount"],
        max_leapfrog_steps: int = _CHEES["max_leapfrog_steps"],
    ):
        if int(num_chains) != num_chains or num_chains < 2 or num_chains % 2:
            raise ValueError(
                "num_chains must be even and at least 2 (half go up the ladder, "
                f"half go down); got {num_chains!r}."
            )
        if ti_error not in TI_ERRORS:
            raise ValueError(f"ti_error must be one of {TI_ERRORS}; got {ti_error!r}.")
        self.betas = check_ladder(ladder)
        if np.ndim(pilot_betas) == 0:
            if int(pilot_betas) != pilot_betas or pilot_betas < 2:
                raise ValueError(f"pilot_betas must be >= 2; got {pilot_betas!r}.")
            self.pilot_betas = jnp.linspace(0.0, 1.0, int(pilot_betas))
        else:
            self.pilot_betas = check_ladder(pilot_betas)
        if not 1 <= num_groups <= self.betas.shape[0]:
            raise ValueError("num_groups must be between 1 and the number of rungs.")
        self.model = model
        self.reference = reference
        self.reference_args = reference_args
        self.reference_kwargs = reference_kwargs
        self.num_chains = int(num_chains)
        self.ti_error = ti_error
        self.num_groups = num_groups
        self.store_trace = store_trace
        self.chain_batch_size = chain_batch_size
        self.pilot_num_warmup = pilot_num_warmup
        self.jitter_amount = jitter_amount
        self.max_leapfrog_steps = max_leapfrog_steps

    # ---- pieces -------------------------------------------------------------

    def _compile(self, model_args, model_kwargs):
        if self.reference is None:
            return compile_model(self.model, model_args, model_kwargs)
        return compile_path(
            self.model,
            self.reference,
            model_args,
            model_kwargs,
            self.reference_args,
            self.reference_kwargs,
        )

    def _error_method(self) -> str:
        if self.ti_error != "auto":
            return self.ti_error
        per_direction = self.num_chains // 2
        return "chains" if per_direction >= MIN_CHAINS_FOR_CHAINS_ERROR else "batches"

    def _pilot(self, compiled):
        """A jitted ChEES warmup at a traced beta, as ChEES runs it."""
        _, unravel = ravel_pytree(compiled.prototype)
        num_chains = self.num_chains // 2
        first = int(_CHEES["first_phase_fraction"] * self.pilot_num_warmup)
        second = self.pilot_num_warmup - first
        cap = min(_CHEES["first_phase_max_leapfrog_steps"], self.max_leapfrog_steps)

        @jax.jit
        def pilot(key, positions, beta):
            def logdensity(x):
                return compiled.tempered_logdensity_fn(unravel(x), beta)

            first_key, second_key = jax.random.split(key)
            step, imm, states = _CHEES["initial_step_size"], None, None
            gradients = jnp.zeros((), positions.dtype)
            num_flagged = jnp.zeros((), jnp.int32)
            if first > 0:
                settled = settle_chains(
                    logdensity,
                    positions,
                    first_key,
                    first,
                    _CHEES["first_phase_max_extensions"],
                    cap,
                    _CHEES["initial_step_size"],
                    _CHEES["outlier_threshold"],
                    STIFF_RATIO,
                )
                step, imm, num_flagged = pilot_start(
                    settled.states.logdensity,
                    settled.step_sizes,
                    settled.inverse_mass_matrices,
                )
                states, positions = settled.states, settled.states.position
                gradients = gradients + jnp.sum(settled.gradients)
            warmup = within_chain_chees_warmup(
                logdensity,
                num_chains,
                jitter_amount=self.jitter_amount,
                target_acceptance_rate=_CHEES["target_acceptance_rate"],
                decay_rate=_CHEES["decay_rate"],
                max_leapfrog_steps=self.max_leapfrog_steps,
                initial_inverse_mass_matrix=imm,
            )
            (states, parameters), trace = warmup.run(
                second_key,
                positions,
                step,
                optax.adam(_CHEES["learning_rate"]),
                second,
                initial_states=states,
            )
            step = parameters["step_size"]
            (num_leapfrog,) = parameters["integration_steps_params"]
            gradients = gradients + jnp.sum(trace.info.num_integration_steps)
            return (
                states.position,
                step,
                parameters["inverse_mass_matrix"],
                num_leapfrog * step,
                gradients,
                num_flagged,
            )

        return pilot

    # ---- public -----------------------------------------------------------------

    def tune(
        self, rng_key: jax.Array, *model_args, init=None, **model_kwargs
    ) -> Tuning:
        """Run the pilot warmups; return a :class:`~numpyro_blackjax.results.Tuning`.

        ``init`` is where the first pilot's chains start: any ``init`` that
        :class:`~numpyro_blackjax.ChEES` takes. It defaults to prior draws
        for a model alone; a ``reference`` needs draws from its posterior.
        Sites only the model has, which such draws lack, are drawn from the
        model's prior given the other sites. Draws that include every site are
        used as given.
        """
        compiled = self._compile(model_args, model_kwargs)
        if init is None:
            init = "prior"
        init_key, pilot_key = jax.random.split(rng_key)
        positions = starting_positions(
            compiled,
            init,
            init_key,
            self.num_chains // 2,
            model_call=ModelCall(self.model, model_args, model_kwargs),
        )
        # Sites only the model has (starting points from the reference lack
        # them) are drawn from the model's prior given the others.
        positions = compiled.complete_fn(jax.random.fold_in(init_key, 1), positions)
        positions = ravel_particles(positions)
        pilot = self._pilot(compiled)
        out = []
        for p, beta in enumerate(self.pilot_betas):
            result = pilot(jax.random.fold_in(pilot_key, p), positions, beta)
            positions = result[0]
            out.append(result)
        final, step, imm, length, gradients, flagged = zip(*out, strict=True)
        flagged = [int(f) for f in flagged]
        if any(flagged):
            warnings.warn(
                "ThermodynamicIntegration: after the first warmup phase of the pilots "
                f"at beta = {np.asarray(self.pilot_betas).tolist()}, {flagged} of "
                f"{self.num_chains // 2} chains had log density far below the others "
                f"(threshold {_CHEES['outlier_threshold']} robust sds). They were left "
                "out of the starting step size and metric but not moved, so they may "
                "be stuck; check result.gap and the starting points (init).",
                stacklevel=2,
            )
        return Tuning(
            betas=self.pilot_betas,
            step_size=jnp.stack(step),
            inverse_mass_matrix=jnp.stack(imm),
            trajectory_length=jnp.stack(length),
            positions_beta0=final[0],
            positions_beta1=final[-1],
            num_gradients=sum(gradients),
        )

    def run(
        self,
        rng_key: jax.Array,
        *model_args,
        tuning: Tuning | None = None,
        init=None,
        **model_kwargs,
    ) -> TIResult:
        """Tune (unless ``tuning`` is given), sweep, and estimate.

        ``init`` is passed to :meth:`tune`; it is unused with ``tuning``.
        The same key gives the same result, with or without a ``tuning`` that
        :meth:`tune` made from the first of ``jax.random.split(rng_key, 3)``.

        Raises ``ValueError`` if :math:`\\Delta` was not finite at any rung,
        naming the rungs: any estimate would then be meaningless.
        """
        tune_key, sweep_key, bootstrap_key = jax.random.split(rng_key, 3)
        if tuning is None:
            tuning = self.tune(tune_key, *model_args, init=init, **model_kwargs)
        compiled = self._compile(model_args, model_kwargs)
        m = self.num_chains // 2
        if tuning.positions_beta0.shape != (m, compiled.dim) or (
            tuning.positions_beta1.shape != (m, compiled.dim)
        ):
            raise ValueError(
                f"The tuning has states of shape {tuning.positions_beta0.shape}; this "
                f"sampler needs ({m}, {compiled.dim})."
            )
        method = self._error_method()
        state = run_sweep(
            compiled,
            self.betas,
            tuning,
            sweep_key,
            keep_trace=self.store_trace or method == "batches",
            jitter_amount=self.jitter_amount,
            max_leapfrog_steps=self.max_leapfrog_steps,
            chain_batch_size=self.chain_batch_size,
        )
        nonfinite = np.flatnonzero(np.asarray(state.num_nonfinite).sum(0))
        if nonfinite.size:
            shown = nonfinite[:10].tolist()
            more = "" if nonfinite.size <= 10 else f" and {nonfinite.size - 10} more"
            raise ValueError(
                f"Delta (the log likelihood, or the difference of log joints) was not "
                f"finite at rungs {shown}{more}, beta = "
                f"{np.asarray(self.betas)[nonfinite[:10]].tolist()}. Every estimate "
                "would be meaningless: the model must be finite wherever the "
                "reference (or prior) has mass."
            )

        sums = state.ti_sum.reshape(2, m)
        log_weights = state.log_weight.reshape(2, m)
        errors = None
        if method == "batches":
            errors = tuple(
                estimators.batches_error(
                    self.betas, state.trace_delta[d], self.num_groups
                )
                for d in range(2)
            )
        ti = estimators.ti_estimate(sums[0], sums[1], method, errors=errors)
        gap = (jnp.mean(sums[1]) - jnp.mean(sums[0]), 2.0 * ti[1], method)
        estimates = {
            "ti": ti,
            "ais": estimators.ais_estimate(log_weights[0], bootstrap_key),
            "bar": estimators.bar_estimate(log_weights[0], log_weights[1]),
        }
        _, unravel = ravel_pytree(compiled.prototype)
        trace = None
        if self.store_trace:
            trace = {"delta": state.trace_delta, "acceptance": state.trace_acceptance}
        return TIResult(
            betas=self.betas,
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
            model_call=ModelCall(self.model, model_args, model_kwargs),
        )
