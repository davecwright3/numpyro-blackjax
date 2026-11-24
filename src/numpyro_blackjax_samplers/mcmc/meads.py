"""MEADS: ensemble-tuned generalized HMC."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import blackjax
import jax
import jax.numpy as jnp
from blackjax.adaptation.base import get_filter_adapt_info_fn

from numpyro_blackjax_samplers.mcmc._run import (
    check_superchains,
    compile_for_mcmc,
    flatten_if_needed,
    sample_chains,
    starting_positions,
)
from numpyro_blackjax_samplers.results import MCMCResult

__all__ = ["MEADS"]


class MEADS:
    """MEADS (Hoffman & Sountsov 2022) on a NumPyro model.

    Generalized HMC: one leapfrog step per transition, with partially
    refreshed, persistent momentum and a non-reversible slice acceptance.
    Cross-fold heuristics set the step size, damping and a diagonal metric
    from the ensemble, without dual averaging. Every chain does the same work
    per transition, so vectorising the chains wastes nothing. Sampling then
    continues with the parameters averaged over folds and fixed. The class
    wraps :func:`blackjax.meads_adaptation` and :func:`blackjax.ghmc`.

    Each transition is one leapfrog step, so successive transitions are
    strongly correlated. Use ``thinning`` to keep fewer, less correlated
    draws.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites.
    num_chains
        Chains run together; must be divisible by ``num_folds``.
    num_warmup, num_samples, thinning
        As for :class:`~numpyro_blackjax_samplers.ChEES`.
    num_folds
        Folds of the cross-fold adaptation. The paper uses 4.
    step_size_multiplier, damping_slowdown
        Constants of the heuristics. The paper's defaults are 0.5 and 1.
    low_rank_rank
        Rank of a low-rank-plus-diagonal momentum metric, Blackjax's MEADS-LRD
        extension. The metric is estimated from all chains over the last
        ``low_rank_window_fraction`` of warmup. ``None`` gives a diagonal
        metric.
    low_rank_window_fraction
        See ``low_rank_rank``.
    init
        Where the chains start. ``"uniform"`` (default) draws uniformly in
        ``(-2, 2)`` in unconstrained space, NumPyro's default for NUTS. The
        points are spread out enough for ``r_hat`` to mean something, without
        the far tails of a broad prior.

        Other choices:

        - ``"prior"``: prior draws. They are more dispersed. MEADS's step-size
          heuristic can collapse when the prior is much wider than the
          posterior.
        - ``"pathfinder"``: draws from Pathfinder runs (Zhang et al. 2022)
          started uniformly, one path per superchain or up to 8 paths. The
          Pathfinder Gaussian sits near the posterior mode. It fixed stuck
          chains on a 24-D hierarchical model, whose mode is in the bulk. On
          a 4298-D PTA noise model the mode is hundreds of posterior sds out
          in some red-noise parameters, and ChEES collapsed.
        - ``"advi"``: fits NumPyro's ``AutoDiagonalNormal`` guide by SVI and
          draws the starting points from it. The ELBO keeps the guide near
          the bulk of the posterior, not at the mode. The draws are less
          dispersed than the posterior, so ``r_hat`` is a weaker check. Any
          NumPyro autoguide class or instance, such as
          ``AutoLowRankMultivariateNormal``, is fitted the same way. This is
          the ChEES default.
        - draws from a previous SMC or MCMC result, or a dict of
          unconstrained positions with leaves ``(n, ...)``.
    superchains
        Number of superchains, groups of chains that share a starting point.
        With M = num_chains // superchains, chains ``k*M .. (k+1)*M - 1``
        start at point k, drawn as ``init`` sets. Nested R-hat (Margossian et
        al. 2024) needs this layout to judge convergence from many short
        chains. Pass ``result.superchain_ids`` to ``arviz.rhat_nested``,
        which needs at least 4 draws per chain. The default, None, starts
        every chain at its own point.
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
        superchains: int | None = None,
        prior_factor_sites: tuple[str, ...] = (),
    ):
        self.superchain_size = check_superchains(num_chains, superchains)
        self.superchains = superchains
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
        positions = starting_positions(
            compiled, self.init, init_key, self.num_chains, self.superchains,
            logdensity_fn, (self.model, model_args, model_kwargs),
        )
        logdensity_fn, positions, unflatten_draws = flatten_if_needed(
            compiled, logdensity_fn, positions
        )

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
        positions = unflatten_draws(positions)
        return MCMCResult(
            positions=positions,
            acceptance_rate=accept,
            is_divergent=divergent,
            num_integration_steps=steps,
            parameters=dict(parameters),
            warmup_acceptance_rate=warmup_accept,
            warmup_step_size=warmup_step_size,
            _constrain=compiled.constrain,
            superchain_size=self.superchain_size,
            num_warmup_gradients=float(self.num_warmup),  # one leapfrog step per transition
        )
