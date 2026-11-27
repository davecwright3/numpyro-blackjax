"""Adjusted MCLMC: Metropolis-adjusted microcanonical HMC on many chains."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
from blackjax.adaptation.window_adaptation import build_schedule
from blackjax.diagnostics import effective_sample_size
from blackjax.mcmc import adjusted_mclmc_dynamic
from blackjax.mcmc.adjusted_mclmc import rescale
from blackjax.mcmc.integrators import isokinetic_mclachlan
from blackjax.optimizers.dual_averaging import dual_averaging

from numpyro_blackjax._progress import Progress
from numpyro_blackjax.geometry import fisher_diag
from numpyro_blackjax.mcmc._run import (
    check_extra_fields,
    check_superchains,
    compile_for_mcmc,
    flatten_positions,
    sample_chains,
    starting_positions,
)
from numpyro_blackjax.model import ModelCall
from numpyro_blackjax.results import MCMCResult

__all__ = ["AdjustedMCLMC"]

# Blackjax's factor for the adjusted kernel in L = factor * L / ESS-per-step,
# and the range allowed for the mean number of integration steps
L_FACTOR = 0.5
MIN_AVG = 1.1
MAX_AVG = 128.0
# fractions of the warmup for the trajectory-length pilot and the final
# step-size adaptation at the new trajectory length
PILOT_FRACTION = 0.1
FINAL_FRACTION = 0.1


def _integration_steps(key, avg_num_steps):
    """Draw a uniform number of integration steps with mean about ``avg_num_steps``."""
    return jnp.ceil(jax.random.uniform(key) * rescale(avg_num_steps)).astype(jnp.int32)


def ensemble_warmup(
    logdensity_fn,
    states,
    rng_key,
    num_steps,
    avg_num_steps,
    target_acceptance_rate,
    initial_imm,
    metric="fisher_diag",
    progress=None,
    initial_step=None,
    windows=True,
    label="AMCLMC warmup",
):
    """Tune one step size and one diagonal metric for all chains together.

    The chains share the kernel parameters at every step. Dual averaging moves
    the step size towards ``target_acceptance_rate``, averaged over chains.
    Blackjax's Stan-style schedule sets the windows. At the end of each slow
    window the metric is re-estimated from every chain's positions over the
    window, and dual averaging restarts from the current step size. With
    ``metric="variance_diag"`` the metric is the variance of the positions.
    With ``"fisher_diag"`` it is ``sqrt(Var[x] / Var[grad log p])``
    (Seyboldt et al.), from the positions and the gradients that the states
    already hold. With ``windows=False`` the metric stays fixed and only the
    step size adapts.

    Returns the final states, the step size, the metric, the per-step mean
    acceptance and step size, and the integration steps per chain.
    """
    num_chains, dim = states.position.shape
    kernel = adjusted_mclmc_dynamic.build_kernel(
        integrator=isokinetic_mclachlan, integration_steps_fn=_integration_steps
    )
    da_init, da_update, da_final = dual_averaging()
    if windows:
        schedule = build_schedule(num_steps)
    else:
        schedule = jnp.zeros((num_steps, 2), jnp.int32)

    def step(carry, xs):
        states, imm, da, stats, gradients = carry
        i, key, (in_window, window_end) = xs
        step_size = jnp.exp(da.log_x)
        keys = jax.random.split(key, num_chains)
        states, info = jax.vmap(
            lambda k, s: kernel(
                k,
                s,
                logdensity_fn,
                step_size,
                inverse_mass_matrix=imm,
                integration_steps_params=(avg_num_steps,),
            )
        )(keys, states)
        accept = jnp.mean(jnp.nan_to_num(info.acceptance_rate, nan=0.0))
        da = da_update(da, target_acceptance_rate - accept)

        # streaming sums of the positions over chains and steps in the window,
        # centred on the metric's last centre to limit round-off
        centre, n, s1, s2, g1, g2 = stats
        x = states.position - centre
        g = states.logdensity_grad
        n = n + in_window * num_chains
        s1 = s1 + in_window * x.sum(0)
        s2 = s2 + in_window * (x**2).sum(0)
        g1 = g1 + in_window * g.sum(0)
        g2 = g2 + in_window * (g**2).sum(0)

        def end_window(_):
            mean = s1 / jnp.maximum(n, 1)
            var = s2 / jnp.maximum(n, 1) - mean**2
            if metric == "fisher_diag":
                grad_var = g2 / jnp.maximum(n, 1) - (g1 / jnp.maximum(n, 1)) ** 2
                new_imm = jnp.sqrt(jnp.maximum(var, 0.0) / jnp.maximum(grad_var, 1e-30))
            else:
                # Stan's shrinkage towards a small constant, n in steps per chain
                m = n / num_chains
                new_imm = (m / (m + 5.0)) * var + 1e-3 * (5.0 / (m + 5.0))
            ok = jnp.all(jnp.isfinite(new_imm)) & jnp.all(new_imm > 0) & (n > 0)
            new_imm = jnp.where(ok, new_imm, imm)
            zero = jnp.zeros(dim)
            return (
                new_imm,
                da_init(jnp.exp(da.log_x)),
                (centre + mean, 0.0, zero, zero, zero, zero),
            )

        def keep(_):
            return imm, da, (centre, n, s1, s2, g1, g2)

        imm, da, stats = jax.lax.cond(window_end == 1, end_window, keep, None)
        gradients = gradients + info.num_integration_steps
        if progress is not None:
            progress.steps(label, i, num_steps, accept=accept)
        return (states, imm, da, stats, gradients), (accept, step_size)

    # MCLMC's step size scales as sqrt(dim) once the metric whitens the target
    if initial_step is None:
        initial_step = 0.25 * jnp.sqrt(dim)
    centre = jnp.mean(states.position, axis=0)
    zero = jnp.zeros(dim)
    stats = (centre, 0.0, zero, zero, zero, zero)
    carry = (
        states,
        initial_imm,
        da_init(initial_step),
        stats,
        jnp.zeros(num_chains, jnp.int32),
    )
    xs = (
        jnp.arange(num_steps),
        jax.random.split(rng_key, num_steps),
        (schedule[:, 0].astype(float), schedule[:, 1]),
    )
    (states, imm, da, _, gradients), (accept, step_sizes) = jax.lax.scan(
        step, carry, xs
    )
    step_size = da_final(da)
    return states, step_size, imm, accept, step_sizes, gradients


def trajectory_length_pilot(
    logdensity_fn, states, rng_key, num_steps, step_size, imm, avg
):
    """Set the trajectory length from the autocorrelation of a short pilot run.

    Runs all chains for ``num_steps`` transitions with mean ``avg`` integration
    steps and estimates the effective sample size per transition of each
    coordinate over all chains. Blackjax's rule for adjusted MCLMC,
    ``L = 0.5 * L_pilot / (ESS per transition)``, with the ESS averaged over
    coordinates, gives the new mean number of integration steps. The value is
    clipped to ``[MIN_AVG, MAX_AVG]``, and a non-finite value falls back to
    ``avg``.

    Returns the final states, the new mean number of integration steps and the
    integration steps per chain.
    """
    num_chains = states.position.shape[0]
    kernel = adjusted_mclmc_dynamic.build_kernel(
        integrator=isokinetic_mclachlan, integration_steps_fn=_integration_steps
    )

    def step(states, key):
        states, info = jax.vmap(
            lambda k, s: kernel(
                k,
                s,
                logdensity_fn,
                step_size,
                inverse_mass_matrix=imm,
                integration_steps_params=(avg,),
            )
        )(jax.random.split(key, num_chains), states)
        return states, (states.position, info.num_integration_steps)

    states, (positions, steps) = jax.lax.scan(
        step, states, jax.random.split(rng_key, num_steps)
    )
    ess = effective_sample_size(jnp.swapaxes(positions, 0, 1))  # (dim,)
    ess_per_transition = jnp.mean(ess) / (num_chains * num_steps)
    new_avg = L_FACTOR * avg / ess_per_transition
    new_avg = jnp.where(jnp.isfinite(new_avg), jnp.clip(new_avg, MIN_AVG, MAX_AVG), avg)
    return states, new_avg, steps.sum(0)


class AdjustedMCLMC:
    """Metropolis-adjusted microcanonical HMC (Robnik et al. 2025) on many chains.

    Each transition fully refreshes the momentum, integrates the isokinetic
    dynamics of microcanonical HMC for a random number of steps, then accepts or
    rejects the end point. The class wraps :func:`blackjax.adjusted_mclmc_dynamic`.

    Blackjax's tuner, :func:`blackjax.adjusted_mclmc_find_L_and_step_size`,
    adapts a single chain. Per-chain metric estimates from a few hundred
    transitions failed on some chains in float32 on a GPU. This class tunes the
    ensemble instead. All chains share one step size and one diagonal metric.
    Dual averaging sets the step size from the acceptance rate averaged over
    chains. Blackjax's Stan-style windows set the metric from the positions of
    every chain in each window. Sampling then runs with the final step size,
    metric and trajectory length fixed.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites and at least 2 latent
        dimensions. ``run`` raises ``ValueError`` for a model with one.
    num_chains, num_warmup, num_samples, thinning
        Chains run together, warmup transitions, draws kept per chain and
        transitions per kept draw.
    target_acceptance_rate
        Target of the step-size adaptation for the acceptance rate averaged
        over chains. The default, 0.65, is Blackjax's for this kernel.
    target_num_integration_steps
        Mean number of integration steps per transition during the windowed
        warmup. The default, 2, is Blackjax's. With ``tune_trajectory`` it is
        only the starting value.
    tune_trajectory
        After the windowed warmup, set the trajectory length from the
        autocorrelation of a pilot run of all chains, by Blackjax's rule, then
        adapt the step size again at the new length. The pilot and the final
        adaptation each take a tenth of ``num_warmup``. The mean number of
        integration steps is clipped to [1.1, 128]. The best value depends on
        the target: 8 on a 204-D hierarchical model, 4 on a 25-D logistic
        regression.
    metric
        Diagonal metric estimator. ``"variance_diag"`` (default) is the
        variance of the positions of all chains. ``"fisher_diag"`` is
        ``sqrt(Var[x] / Var[grad log p])`` from their positions and gradients.
        With the trajectory length tuned, ``"fisher_diag"`` was no better on
        four test targets and 30% worse on a 204-D hierarchical model. Other
        values raise ``ValueError``.
    init
        Where the chains start: ``"advi"`` (default), ``"uniform"``,
        ``"prior"``, ``"pathfinder"``, a NumPyro autoguide class or instance,
        a previous result, or a dict of unconstrained positions with leaves
        ``(n, ...)``. See :class:`~numpyro_blackjax.ChEES` for each
        choice.
    superchains
        Number of superchains, groups of chains that share a starting point,
        for nested R-hat. It must be at least 2 and split ``num_chains`` into
        groups of at least 2 chains, or the constructor raises ``ValueError``.
        The default, None, starts every chain at its own point.
    extra_fields
        Per-draw stats to record in ``result.extra_fields``; see
        :class:`~numpyro_blackjax.ChEES`.
    progress_bar
        Show tqdm bars for warmup and sampling.
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_chains: int = 128,
        num_warmup: int = 1000,
        num_samples: int = 1000,
        thinning: int = 1,
        target_acceptance_rate: float = 0.65,
        target_num_integration_steps: float = 2.0,
        metric: str = "variance_diag",
        tune_trajectory: bool = True,
        init: Any = "advi",
        superchains: int | None = None,
        extra_fields: tuple[str, ...] = (),
        progress_bar: bool = False,
    ):
        self.extra_fields = check_extra_fields(extra_fields)
        self.superchain_size = check_superchains(num_chains, superchains)
        self.superchains = superchains
        self.model = model
        self.num_chains = num_chains
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.thinning = thinning
        self.target_acceptance_rate = target_acceptance_rate
        self.target_num_integration_steps = target_num_integration_steps
        if metric not in ("fisher_diag", "variance_diag"):
            raise ValueError('metric must be "fisher_diag" or "variance_diag".')
        self.metric = metric
        self.tune_trajectory = tune_trajectory
        self.init = init
        self.progress_bar = progress_bar

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> MCMCResult:
        """Warm up and sample, passing ``model_args`` and ``model_kwargs`` to the model.

        Returns an :class:`MCMCResult`. Its ``parameters`` hold ``step_size``,
        ``L`` (the mean trajectory length), ``avg_num_integration_steps`` and
        ``inverse_mass_matrix``. Its ``warmup_acceptance_rate`` is NaN during
        the trajectory-length pilot.
        """
        model_call = ModelCall(self.model, model_args, model_kwargs)
        compiled, logdensity_fn = compile_for_mcmc(self.model, model_args, model_kwargs)
        init_key, warmup_key, sample_key = jax.random.split(rng_key, 3)
        positions = starting_positions(
            compiled,
            self.init,
            init_key,
            self.num_chains,
            self.superchains,
            model_call=model_call,
        )
        logdensity_fn, positions, unflatten_draws = flatten_positions(
            compiled, logdensity_fn, positions
        )
        if positions.shape[1] < 2:
            raise ValueError(
                "AdjustedMCLMC needs at least 2 latent dimensions: in one dimension "
                "the unit velocity of the isokinetic dynamics can only be +1 or -1."
            )
        avg = self.target_num_integration_steps
        progress = Progress(self.progress_bar)

        @jax.jit
        def run(warmup_key, sample_key, positions):
            init_key, tune_key = jax.random.split(warmup_key)
            states = jax.vmap(
                lambda x, k: adjusted_mclmc_dynamic.init(x, logdensity_fn, k)
            )(positions, jax.random.split(init_key, self.num_chains))
            # start the metric from the spread of the starting points, if any
            if self.metric == "fisher_diag":
                spread = fisher_diag(positions, states.logdensity_grad)
            else:
                spread = jnp.var(positions, axis=0)
            initial_imm = jnp.where(jnp.isfinite(spread) & (spread > 0), spread, 1.0)
            pilot_steps = final_steps = 0
            if self.tune_trajectory:
                pilot_steps = max(int(PILOT_FRACTION * self.num_warmup), 1)
                final_steps = max(int(FINAL_FRACTION * self.num_warmup), 1)
            window_steps = self.num_warmup - pilot_steps - final_steps
            keys = jax.random.split(tune_key, 3)
            states, step_size, imm, accept, step_sizes, gradients = ensemble_warmup(
                logdensity_fn,
                states,
                keys[0],
                window_steps,
                avg,
                self.target_acceptance_rate,
                initial_imm,
                self.metric,
                progress,
            )
            new_avg = jnp.asarray(avg, float)
            if self.tune_trajectory:
                states, new_avg, pilot_gradients = trajectory_length_pilot(
                    logdensity_fn, states, keys[1], pilot_steps, step_size, imm, avg
                )
                # the trajectory is longer or shorter now: adapt the step size again
                states, step_size, _, accept2, step_sizes2, final_gradients = (
                    ensemble_warmup(
                        logdensity_fn,
                        states,
                        keys[2],
                        final_steps,
                        new_avg,
                        self.target_acceptance_rate,
                        imm,
                        self.metric,
                        progress,
                        initial_step=step_size,
                        windows=False,
                        label="AMCLMC final warmup",
                    )
                )
                accept = jnp.concatenate(
                    [accept, jnp.full(pilot_steps, jnp.nan), accept2]
                )
                step_sizes = jnp.concatenate(
                    [step_sizes, jnp.full(pilot_steps, step_sizes[-1]), step_sizes2]
                )
                gradients = gradients + pilot_gradients + final_gradients
            algorithm = blackjax.adjusted_mclmc_dynamic(
                logdensity_fn,
                step_size=step_size,
                integration_steps_fn=_integration_steps,
                integration_steps_params=(new_avg,),
                integrator=isokinetic_mclachlan,
                inverse_mass_matrix=imm,
            )
            _, draws = sample_chains(
                sample_key,
                algorithm.step,
                states,
                self.num_samples,
                self.thinning,
                progress,
                self.extra_fields,
            )
            parameters = {
                "step_size": step_size,
                "L": new_avg * step_size,
                "avg_num_integration_steps": new_avg,
                "inverse_mass_matrix": imm,
            }
            return parameters, (accept, step_sizes), jnp.mean(gradients), draws

        try:
            parameters, (warmup_accept, warmup_step_size), gradients, draws = run(
                warmup_key, sample_key, positions
            )
        finally:
            progress.close()
        positions, accept, divergent, steps, extras = draws
        return MCMCResult(
            positions=unflatten_draws(positions),
            acceptance_rate=accept,
            is_divergent=divergent,
            num_integration_steps=steps,
            parameters=parameters,
            warmup_acceptance_rate=warmup_accept,
            warmup_step_size=warmup_step_size,
            _constrain=compiled.constrain,
            superchain_size=self.superchain_size,
            num_warmup_gradients=float(gradients),
            extra_fields=extras,
            model_call=model_call,
        )
