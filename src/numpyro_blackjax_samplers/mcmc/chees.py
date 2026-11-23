"""ChEES-HMC: ensemble-tuned HMC with a jittered trajectory length."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
import optax
from blackjax.adaptation.base import get_filter_adapt_info_fn

from numpyro_blackjax_samplers.mcmc._run import (
    check_superchains,
    compile_for_mcmc,
    flatten_if_needed,
    outlier_chains,
    sample_chains,
    starting_positions,
)
from numpyro_blackjax_samplers.mcmc._run import restart_outliers as restart_outlier_chains
from numpyro_blackjax_samplers.results import MCMCResult

__all__ = ["ChEES"]


class ChEES:
    """ChEES-HMC (Hoffman, Radul & Sountsov 2021) on a NumPyro model.

    Many chains run in lockstep. During warmup the step size is tuned by dual
    averaging to a target acceptance rate and the trajectory length by
    maximising the ChEES criterion across chains; each transition uses a
    jittered fraction of that length. Every chain does the same number of
    leapfrog steps per transition, so vectorising the chains wastes no work
    (unlike NUTS). Sampling then continues with the tuned parameters fixed.
    Wraps :func:`blackjax.chees_adaptation` and :func:`blackjax.dynamic_hmc`.

    Warmup runs in two phases. The first (``first_phase_fraction`` of
    ``num_warmup``, at most ``first_phase_max_leapfrog_steps`` per
    transition) only brings the chains into the posterior. The second starts a
    fresh adaptation from there. A single warmup from dispersed starting
    points estimates the diagonal metric from chains that are still
    contracting; on a 204-dimensional hierarchical regression this left the
    step size at 0.01 (NUTS: 0.25) and the trajectory at 750 leapfrog steps,
    and a longer warmup did not recover. Restarting gave step size 0.32, 18
    leapfrog steps and 3.5x fewer gradients per effective sample than NUTS;
    on small targets it changes nothing.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites.
    num_chains
        Chains run together; the adaptation pools them.
    num_warmup, num_samples
        Warmup transitions, and draws kept per chain after warmup.
    thinning
        Transitions per kept draw.
    initial_step_size
        Starting step size for dual averaging.
    learning_rate
        Adam learning rate for the trajectory length (the paper's 0.025).
    target_acceptance_rate
        Dual-averaging target for the *harmonic* mean of the chains'
        acceptance probabilities (the paper's choice). The arithmetic mean
        reported in the result is therefore higher, typically 0.8-0.9.
    mass_matrix
        ``"diagonal"`` (default): a diagonal inverse mass matrix estimated
        from all chains over the second half of warmup, plus Blackjax's
        trajectory-length floor for directions it cannot remove. ``None``:
        identity, as in the paper.
    jitter_amount
        Fraction of the trajectory length that is jittered.
    max_leapfrog_steps
        Upper bound on leapfrog steps per transition.
    decay_rate
        Weight of recent iterations in the moving averages of the tuned values.
    first_phase_fraction
        Share of ``num_warmup`` spent in the first warmup phase; 0 gives a
        single Blackjax warmup.
    first_phase_max_leapfrog_steps
        Cap on leapfrog steps per transition in the first phase, which keeps it
        cheap if its adaptation goes astray.
    init
        Where the chains start. ``"uniform"`` (default): uniform in ``(-2, 2)``
        in unconstrained space, NumPyro's default for NUTS; spread out enough
        for ``r_hat`` to mean something, without the far tails of a broad
        prior. ``"prior"``: prior draws (more dispersed; MEADS's step-size
        heuristic can collapse when the prior is much wider than the
        posterior). ``"pathfinder"``: draws from Pathfinder runs (Zhang et al.
        2022) started uniformly as above, one path per superchain or up to 8
        paths. Its Gaussian sits near the posterior mode: good when the mode is
        in the bulk (fixed stuck chains on a 24-D hierarchical model), bad when
        it is not (a 4298-D PTA noise model, whose mode is hundreds of
        posterior sds out in some red-noise parameters: ChEES collapsed). Or
        draws from a previous result
        (SMC or MCMC) or a dict of unconstrained positions with leaves
        ``(n, ...)``.
    outlier_threshold
        Chains whose log density at the end of a warmup phase is this many
        robust standard deviations below the median over chains are flagged
        as outliers (see :func:`outlier_chains`): stuck far from the bulk, as
        in a hierarchical regression where 4 of 32 chains sat at log density
        -70,000 to -355,000 against a median of -529 and dragged the shared
        step size down for all. If any are still flagged when sampling starts
        a warning is raised; counts are in ``result.parameters``.
    restart_outliers
        At the end of the first warmup phase, move flagged chains (whole
        superchains, with ``superchains``) onto copies of random healthy
        chains, so the second phase tunes from healthy chains only. Off by
        default: this cannot bias the draws (sampling starts after it, and the
        kernel leaves the posterior invariant), but on a posterior with a
        genuine separated mode of much lower density it would remove the
        evidence of that mode. Needs ``first_phase_fraction > 0``; does
        nothing unless more than half the chains are healthy.
    superchains
        Start the chains in this many groups ("superchains"): chains
        ``k*M .. (k+1)*M - 1`` (M = num_chains // superchains) share starting
        point k, drawn as ``init`` says. This is the layout nested R-hat
        (Margossian et al. 2024) needs to judge convergence from many short
        chains; pass ``result.superchain_ids`` to ``arviz.rhat_nested``
        (ArviZ needs at least 4 draws per chain). Default None: every chain
        starts at its own point.
    prior_factor_sites
        Factor sites that belong to the prior (see :func:`compile_model`).
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_chains: int = 128,
        num_warmup: int = 1000,
        num_samples: int = 1000,
        thinning: int = 1,
        initial_step_size: float = 0.1,
        learning_rate: float = 0.025,
        target_acceptance_rate: float = 0.651,
        mass_matrix: str | None = "diagonal",
        jitter_amount: float = 1.0,
        max_leapfrog_steps: int = 1000,
        decay_rate: float = 0.5,
        first_phase_fraction: float = 0.5,
        first_phase_max_leapfrog_steps: int = 64,
        init: Any = "uniform",
        outlier_threshold: float = 20.0,
        restart_outliers: bool = False,
        superchains: int | None = None,
        prior_factor_sites: tuple[str, ...] = (),
    ):
        self.superchain_size = check_superchains(num_chains, superchains)
        self.superchains = superchains
        if mass_matrix not in (None, "diagonal"):
            raise ValueError("mass_matrix must be 'diagonal' or None.")
        if num_chains < 2:
            raise ValueError("ChEES adapts across chains; use num_chains >= 2.")
        self.model = model
        self.num_chains = num_chains
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.thinning = thinning
        self.initial_step_size = initial_step_size
        self.learning_rate = learning_rate
        self.target_acceptance_rate = target_acceptance_rate
        self.mass_matrix = mass_matrix
        self.jitter_amount = jitter_amount
        self.max_leapfrog_steps = max_leapfrog_steps
        self.decay_rate = decay_rate
        if not 0.0 <= first_phase_fraction < 1.0:
            raise ValueError("first_phase_fraction must be in [0, 1).")
        self.first_phase_fraction = first_phase_fraction
        self.first_phase_max_leapfrog_steps = first_phase_max_leapfrog_steps
        self.init = init
        if restart_outliers and first_phase_fraction == 0:
            raise ValueError("restart_outliers needs first_phase_fraction > 0.")
        self.outlier_threshold = outlier_threshold
        self.restart_outliers = restart_outliers
        self.prior_factor_sites = tuple(prior_factor_sites)

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> MCMCResult:
        """Warm up and sample. ``model_args`` / ``model_kwargs`` go to the model."""
        compiled, logdensity_fn = compile_for_mcmc(
            self.model, model_args, model_kwargs, self.prior_factor_sites
        )
        init_key, warmup_key, sample_key = jax.random.split(rng_key, 3)
        positions = starting_positions(
            compiled, self.init, init_key, self.num_chains, self.superchains,
            logdensity_fn,
        )
        logdensity_fn, positions, unflatten_draws = flatten_if_needed(
            compiled, logdensity_fn, positions
        )

        def warmup(max_leapfrog_steps):
            return blackjax.chees_adaptation(
                logdensity_fn,
                self.num_chains,
                jitter_amount=self.jitter_amount,
                target_acceptance_rate=self.target_acceptance_rate,
                decay_rate=self.decay_rate,
                max_leapfrog_steps=max_leapfrog_steps,
                mass_matrix_estimation=self.mass_matrix,
                adaptation_info_fn=get_filter_adapt_info_fn(
                    info_keys={"acceptance_rate", "num_integration_steps"},
                    adapt_state_keys={"step_size"},
                ),
            )

        first_steps = int(self.first_phase_fraction * self.num_warmup)
        second_steps = self.num_warmup - first_steps

        def adapt(key, positions, num_steps, max_leapfrog_steps):
            return warmup(max_leapfrog_steps).run(
                key,
                positions,
                self.initial_step_size,
                optax.adam(self.learning_rate),
                num_steps,
                max_sampling_steps=self.num_samples * self.thinning,
            )

        @jax.jit
        def run(warmup_key, sample_key, positions):
            first_key, second_key = jax.random.split(warmup_key)
            traces = []
            outliers_first = restarted = jnp.zeros((), jnp.int32)
            if first_steps > 0:
                cap = min(self.first_phase_max_leapfrog_steps, self.max_leapfrog_steps)
                (states, _), info = adapt(first_key, positions, first_steps, cap)
                positions = states.position
                flagged = outlier_chains(states.logdensity, self.outlier_threshold)
                outliers_first = flagged.sum()
                if self.restart_outliers:
                    # its own key: with nothing flagged the run is bit-identical
                    positions, restarted_mask = restart_outlier_chains(
                        jax.random.fold_in(warmup_key, 1), positions, flagged,
                        self.superchain_size,
                    )
                    restarted = restarted_mask.sum()
                traces.append(info)
            (states, parameters), info = adapt(
                second_key, positions, second_steps, self.max_leapfrog_steps
            )
            traces.append(info)
            outliers_final = outlier_chains(states.logdensity, self.outlier_threshold).sum()
            kernel = blackjax.dynamic_hmc(logdensity_fn, **parameters)
            _, draws = sample_chains(
                sample_key, kernel.step, states, self.num_samples, self.thinning
            )
            (num_leapfrog_steps,) = parameters["integration_steps_params"]
            tuned = {
                "step_size": parameters["step_size"],
                "inverse_mass_matrix": parameters["inverse_mass_matrix"],
                "num_leapfrog_steps": num_leapfrog_steps,
                "trajectory_length": num_leapfrog_steps * parameters["step_size"],
                "outliers_after_first_phase": outliers_first,
                "restarted_chains": restarted,
                "outliers_at_sampling_start": outliers_final,
            }
            warmup_info = (
                jnp.concatenate([jnp.mean(t.info.acceptance_rate, axis=1) for t in traces]),
                jnp.concatenate([t.adaptation_state.step_size for t in traces]),
                sum(jnp.sum(jnp.mean(t.info.num_integration_steps, axis=1)) for t in traces),
            )
            return tuned, warmup_info, draws

        tuned, (warmup_accept, warmup_step_size, warmup_gradients), draws = run(
            warmup_key, sample_key, positions
        )
        positions, accept, divergent, steps = draws
        positions = unflatten_draws(positions)
        stuck = int(tuned["outliers_at_sampling_start"])
        lagged = int(tuned["outliers_after_first_phase"])
        if lagged and not stuck and not self.restart_outliers:
            warnings.warn(
                f"ChEES: {lagged} of {self.num_chains} chains were far behind the others "
                "after the first warmup phase. They caught up, so the draws are not "
                "affected, but the step size and trajectory were tuned with them and may "
                "be inefficient (seen: 4x more leapfrog steps). Consider a longer warmup "
                "or restart_outliers=True.",
                stacklevel=2,
            )
        if stuck:
            hint = (
                "" if self.restart_outliers else
                " restart_outliers=True moves such chains onto healthy ones after the "
                "first warmup phase, unless the posterior has a genuine separated mode."
            )
            warnings.warn(
                f"ChEES: {stuck} of {self.num_chains} chains started sampling with log "
                f"density far below the others (threshold {self.outlier_threshold} robust "
                "sds): they are likely stuck, and the shared step size was tuned with "
                f"them. Check r_hat / nested R-hat.{hint}",
                stacklevel=2,
            )
        return MCMCResult(
            positions=positions,
            acceptance_rate=accept,
            is_divergent=divergent,
            num_integration_steps=steps,
            parameters=tuned,
            warmup_acceptance_rate=warmup_accept,
            warmup_step_size=warmup_step_size,
            _constrain=compiled.constrain,
            superchain_size=self.superchain_size,
            num_warmup_gradients=float(warmup_gradients),
        )
