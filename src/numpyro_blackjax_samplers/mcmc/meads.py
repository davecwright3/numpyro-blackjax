"""MEADS: ensemble-tuned generalized HMC."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
from blackjax.adaptation.base import get_filter_adapt_info_fn

from numpyro_blackjax_samplers.mcmc._run import (
    compile_for_mcmc,
    sample_chains,
    starting_positions,
)
from numpyro_blackjax_samplers.results import MCMCResult

__all__ = ["MEADS"]


class MEADS:
    """MEADS (Hoffman & Sountsov 2022) on a NumPyro model.

    Generalized HMC: one leapfrog step per transition, with partially
    refreshed (persistent) momentum and a non-reversible slice acceptance.
    Step size, damping and a diagonal metric are set from the ensemble by
    cross-fold heuristics, without dual averaging. Every chain does the same
    work per transition, so vectorising the chains wastes nothing. Sampling
    then continues with the parameters averaged over folds and fixed. Wraps
    :func:`blackjax.meads_adaptation` and :func:`blackjax.ghmc`.

    Successive transitions are strongly correlated (one leapfrog step each);
    use ``thinning`` to keep fewer, less correlated draws.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites.
    num_chains
        Chains run together; must be divisible by ``num_folds``.
    num_warmup, num_samples, thinning
        As for :class:`~numpyro_blackjax_samplers.ChEES`.
    num_folds
        Folds of the cross-fold adaptation (the paper's 4).
    step_size_multiplier, damping_slowdown
        The heuristics' constants (paper defaults 0.5 and 1).
    low_rank_rank
        If given, a low-rank-plus-diagonal momentum metric of this rank,
        estimated from all chains over the last ``low_rank_window_fraction``
        of warmup (Blackjax's MEADS-LRD extension). ``None``: diagonal.
    low_rank_window_fraction
        See ``low_rank_rank``.
    init
        Where the chains start. ``"uniform"`` (default): uniform in ``(-2, 2)``
        in unconstrained space, NumPyro's default for NUTS; spread out enough
        for ``r_hat`` to mean something, without the far tails of a broad
        prior. ``"prior"``: prior draws (more dispersed; MEADS's step-size
        heuristic can collapse when the prior is much wider than the
        posterior). Or draws from a previous result (SMC or MCMC) or a dict of
        unconstrained positions with leaves ``(n, ...)``.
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
        num_folds: int = 4,
        step_size_multiplier: float = 0.5,
        damping_slowdown: float = 1.0,
        low_rank_rank: int | None = None,
        low_rank_window_fraction: float = 0.5,
        init: Any = "uniform",
        prior_factor_sites: tuple[str, ...] = (),
    ):
        if num_chains % num_folds:
            raise ValueError(
                f"num_chains ({num_chains}) must be divisible by num_folds ({num_folds})."
            )
        self.model = model
        self.num_chains = num_chains
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.thinning = thinning
        self.num_folds = num_folds
        self.step_size_multiplier = step_size_multiplier
        self.damping_slowdown = damping_slowdown
        self.low_rank_rank = low_rank_rank
        self.low_rank_window_fraction = low_rank_window_fraction
        self.init = init
        self.prior_factor_sites = tuple(prior_factor_sites)

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> MCMCResult:
        """Warm up and sample. ``model_args`` / ``model_kwargs`` go to the model."""
        compiled, logdensity_fn = compile_for_mcmc(
            self.model, model_args, model_kwargs, self.prior_factor_sites
        )
        init_key, warmup_key, sample_key = jax.random.split(rng_key, 3)
        positions = starting_positions(compiled, self.init, init_key, self.num_chains)

        warmup = blackjax.meads_adaptation(
            logdensity_fn,
            self.num_chains,
            num_folds=self.num_folds,
            step_size_multiplier=self.step_size_multiplier,
            damping_slowdown=self.damping_slowdown,
            adaptation_info_fn=get_filter_adapt_info_fn(
                info_keys={"acceptance_rate"}, adapt_state_keys={"step_size"}
            ),
            low_rank_rank=self.low_rank_rank,
            low_rank_window_fraction=self.low_rank_window_fraction,
        )

        @jax.jit
        def run(warmup_key, sample_key, positions):
            (states, parameters), info = warmup.run(warmup_key, positions, self.num_warmup)
            kernel = blackjax.ghmc(logdensity_fn, **parameters)
            _, draws = sample_chains(
                sample_key, kernel.step, states, self.num_samples, self.thinning
            )
            warmup_info = (
                jnp.mean(info.info.acceptance_rate, axis=1),
                jnp.mean(info.adaptation_state.step_size, axis=1),
            )
            return parameters, warmup_info, draws

        parameters, (warmup_accept, warmup_step_size), draws = run(
            warmup_key, sample_key, positions
        )
        positions, accept, divergent, steps = draws
        return MCMCResult(
            positions=positions,
            acceptance_rate=accept,
            is_divergent=divergent,
            num_integration_steps=steps,
            parameters=dict(parameters),
            warmup_acceptance_rate=warmup_accept,
            warmup_step_size=warmup_step_size,
            _constrain=compiled.constrain,
            num_warmup_gradients=float(self.num_warmup),  # one leapfrog step per transition
        )
