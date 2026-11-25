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

from numpyro_blackjax_samplers._progress import Progress
from numpyro_blackjax_samplers.mcmc._chees_warmup import (
    WarmupTrace,
    settle_chains,
    within_chain_chees_warmup,
)
from numpyro_blackjax_samplers.mcmc._chees_warmup import _AdaptState as WarmupAdaptState
from numpyro_blackjax_samplers.mcmc._chees_warmup import _Info as WarmupInfo
from numpyro_blackjax_samplers.mcmc._run import (
    check_superchains,
    compile_for_mcmc,
    flatten_if_needed,
    outlier_chains,
    sample_chains,
    starting_positions,
)
from numpyro_blackjax_samplers.mcmc._run import (
    restart_outliers as restart_outlier_chains,
)
from numpyro_blackjax_samplers.results import MCMCResult

__all__ = ["ChEES"]

# With restart_outliers="frozen", an outlier chain counts as frozen when its mean
# acceptance over the last quarter of the first warmup phase is below this.
FROZEN_ACCEPTANCE = 0.01
# With first_phase="independent", a chain is unsettled when its own step size is
# this many times below the median. Such a chain is in a much stiffer region than
# the others.
STIFF_RATIO = 10.0


class ChEES:
    """ChEES-HMC (Hoffman, Radul & Sountsov 2021) on a NumPyro model.

    Many chains run in lockstep. During warmup, dual averaging tunes the step
    size and Adam tunes the trajectory length to maximise the ChEES criterion
    across chains. Each transition uses a jittered fraction of that length, the
    same for every chain, so vectorising the chains wastes no work, unlike NUTS.
    The class wraps :func:`blackjax.chees_adaptation` and
    :func:`blackjax.dynamic_hmc`.

    Warmup has two phases. The first, ``first_phase_fraction`` of
    ``num_warmup``, brings the chains into the posterior. With
    ``first_phase="independent"`` (default), each chain tunes its own step
    size and diagonal metric, so chains in stiff regions do not force a tiny
    step size on the rest. The phase is extended by half its length, up to
    ``first_phase_max_extensions`` times, while any chain is an outlier or has
    a step size more than 10 times below the median. The second phase starts a
    shared adaptation at the non-outlier chains' median step size and, with
    ``mass_matrix="within_chain"``, their mean metric. ``first_phase="ensemble"``
    uses the shared adaptation in both phases. It needs up to 1.7 times fewer
    gradients per effective sample on easy targets.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites.
    num_chains
        Number of chains, at least 2. The adaptation pools them.
    num_warmup, num_samples
        Warmup transitions, and draws kept per chain. First-phase extensions
        add transitions beyond ``num_warmup``.
    thinning
        Transitions per kept draw.
    initial_step_size
        Starting step size for dual averaging.
    learning_rate
        Adam learning rate for the trajectory length. The default is the paper's.
    target_acceptance_rate
        Dual-averaging target for the *harmonic* mean of the chains' acceptance
        probabilities, as in the paper. The result reports the arithmetic mean,
        which is higher. An independent first phase targets 0.8 in each chain
        instead.
    mass_matrix
        One of:

        - ``"within_chain"`` (default): a diagonal inverse mass matrix, each
          chain's variance about its own mean averaged over chains, over the
          second half of the second phase. Spread between chains does not
          widen it. Blackjax's trajectory-length floor still applies.
        - ``"diagonal"``: Blackjax's estimator, pooled over chains, so spread
          between chains widens it. On chains split between two modes it was
          25 times too wide.
        - ``None``: identity, as in the paper.
    jitter_amount
        Fraction of the trajectory length that is jittered.
    max_leapfrog_steps
        Upper bound on leapfrog steps per transition.
    decay_rate
        Weight of recent iterations in the moving averages of the tuned step size
        and trajectory length.
    first_phase_fraction
        Share of ``num_warmup`` in the first phase, in ``[0, 1)``. 0 gives a
        single warmup phase.
    first_phase_max_leapfrog_steps
        Cap on leapfrog steps per transition in the first phase, also capped by
        ``max_leapfrog_steps``. With ``first_phase="independent"``, each
        transition uses a uniform random number of steps up to this cap.
    first_phase
        ``"independent"`` or ``"ensemble"``, as described above.
    first_phase_max_extensions
        Most extensions of an independent first phase.
        ``result.parameters["first_phase_extensions"]`` reports how many ran.
    init
        Where the chains start:

        - ``"advi"`` (default): draws from NumPyro's ``AutoDiagonalNormal``
          fitted by SVI with 5000 Adam steps. The ELBO keeps the guide near the
          bulk, not at the mode. On a 4298-D hierarchical model it cut the
          warmup needed from 600 to 200 steps. The draws are less dispersed
          than the posterior, so ``r_hat`` is a weaker check.
        - any NumPyro autoguide class or instance, fitted the same way.
        - ``"uniform"``: uniform in ``(-2, 2)`` in unconstrained space.
        - ``"prior"``: prior draws.
        - ``"pathfinder"``: draws from Pathfinder (Zhang et al. 2022), one path
          per superchain or up to 8 paths. The draws sit near the mode, so avoid
          it when the mode is far from the bulk.
        - draws from a previous SMC or MCMC result, or a dict of unconstrained
          positions with leaves ``(n, ...)``. They are subsampled, or
          resampled with replacement if there are too few.
    outlier_threshold
        Cutoff in robust standard deviations below the median log density over
        chains (see :func:`outlier_chains`). Chains below it at the end of a
        warmup phase are flagged as outliers. They are stuck far from the bulk
        and drag the shared step size down. ``run`` warns if a chain is flagged
        when sampling starts, or was flagged after the first phase and left in
        place. ``result.parameters`` has the counts.
    restart_outliers
        At the end of the first phase, move flagged chains onto copies of random
        healthy chains, or with ``superchains``, whole superchains. The move
        cannot bias the draws, since sampling starts after it and the kernel
        leaves the posterior invariant. Nothing moves unless more than half the
        chains are healthy, or when ``first_phase_fraction=0``. One of:

        - ``"frozen"`` (default): move only outliers with mean acceptance below
          ``FROZEN_ACCEPTANCE`` (0.01) over the last quarter of the unextended
          first phase. Such a chain has not moved, so it is no evidence of a
          mode.
        - ``True``: move every outlier, including chains that move but lag.
          This removes the evidence of a separated low-density mode. Needs
          ``first_phase_fraction > 0``.
        - ``False``: move none.
    superchains
        Number of groups of chains that share a starting point, for nested R-hat
        (Margossian et al. 2024). With M = num_chains // superchains, chains
        ``k*M .. (k+1)*M - 1`` start at point k, drawn by ``init``. It must be
        at least 2 and divide ``num_chains`` into groups of at least 2. Pass
        ``result.superchain_ids`` to ``arviz.rhat_nested``, which needs at least
        4 draws per chain. None (default) starts every chain at its own point.
    prior_factor_sites
        Factor sites that belong to the prior (see :func:`compile_model`).
    progress_bar
        Show tqdm progress bars, updated about 20 times per phase once
        compilation ends. The first warmup phase has a bar only with
        ``first_phase="independent"``, the second only with
        ``mass_matrix="within_chain"``.

    Raises
    ------
    ValueError
        For a value outside those listed above.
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
        mass_matrix: str | None = "within_chain",
        jitter_amount: float = 1.0,
        max_leapfrog_steps: int = 1000,
        decay_rate: float = 0.5,
        first_phase_fraction: float = 0.5,
        first_phase_max_leapfrog_steps: int = 64,
        first_phase: str = "independent",
        first_phase_max_extensions: int = 4,
        init: Any = "advi",
        outlier_threshold: float = 20.0,
        restart_outliers: bool | str = "frozen",
        superchains: int | None = None,
        prior_factor_sites: tuple[str, ...] = (),
        progress_bar: bool = False,
    ):
        self.superchain_size = check_superchains(num_chains, superchains)
        self.superchains = superchains
        if mass_matrix not in (None, "diagonal", "within_chain"):
            raise ValueError("mass_matrix must be 'diagonal', 'within_chain' or None.")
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
        if first_phase not in ("independent", "ensemble"):
            raise ValueError("first_phase must be 'independent' or 'ensemble'.")
        self.first_phase = first_phase
        self.first_phase_max_extensions = first_phase_max_extensions
        self.init = init
        if restart_outliers not in (False, True, "frozen"):
            raise ValueError("restart_outliers must be False, True or 'frozen'.")
        if restart_outliers is True and first_phase_fraction == 0:
            raise ValueError("restart_outliers=True needs first_phase_fraction > 0.")
        self.outlier_threshold = outlier_threshold
        self.restart_outliers = restart_outliers
        self.prior_factor_sites = tuple(prior_factor_sites)
        self.progress_bar = progress_bar

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> MCMCResult:
        """Warm up and sample.

        Parameters
        ----------
        rng_key
            JAX random key.
        *model_args, **model_kwargs
            Passed to the model.

        Returns
        -------
        MCMCResult
            The draws. ``parameters`` holds the tuned ``step_size``,
            ``inverse_mass_matrix``, ``num_leapfrog_steps`` and
            ``trajectory_length``, and the counts ``outliers_after_first_phase``,
            ``restarted_chains``, ``outliers_at_sampling_start`` and
            ``first_phase_extensions``.

        Warns with a ``UserWarning`` about outlier chains, as described under
        ``outlier_threshold``.
        """
        compiled, logdensity_fn = compile_for_mcmc(
            self.model, model_args, model_kwargs, self.prior_factor_sites
        )
        init_key, warmup_key, sample_key = jax.random.split(rng_key, 3)
        positions = starting_positions(
            compiled,
            self.init,
            init_key,
            self.num_chains,
            self.superchains,
            logdensity_fn,
            (self.model, model_args, model_kwargs),
        )
        within = self.mass_matrix == "within_chain"
        independent = (
            self.first_phase == "independent" and self.first_phase_fraction > 0
        )
        logdensity_fn, positions, unflatten_draws = flatten_if_needed(
            compiled, logdensity_fn, positions, force=within or independent
        )

        def warmup(max_leapfrog_steps, initial_imm=None):
            if within:
                return within_chain_chees_warmup(
                    logdensity_fn,
                    self.num_chains,
                    jitter_amount=self.jitter_amount,
                    target_acceptance_rate=self.target_acceptance_rate,
                    decay_rate=self.decay_rate,
                    max_leapfrog_steps=max_leapfrog_steps,
                    initial_inverse_mass_matrix=initial_imm,
                )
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

        progress = Progress(self.progress_bar)

        def adapt(
            key,
            positions,
            num_steps,
            max_leapfrog_steps,
            step_size,
            initial_imm=None,
            initial_states=None,
            progress=None,
        ):
            extra = {} if initial_states is None else {"initial_states": initial_states}
            if progress is not None and within:
                extra["progress"] = progress
            return warmup(max_leapfrog_steps, initial_imm).run(
                key,
                positions,
                step_size,
                optax.adam(self.learning_rate),
                num_steps,
                max_sampling_steps=self.num_samples * self.thinning,
                **extra,
            )

        @jax.jit
        def run(warmup_key, sample_key, positions):
            first_key, second_key = jax.random.split(warmup_key)
            traces = []
            outliers_first = restarted = jnp.zeros((), jnp.int32)
            step_size, initial_imm = self.initial_step_size, None
            extensions = jnp.zeros((), jnp.int32)
            first_phase_gradients = jnp.zeros(())
            carried_states = None
            if first_steps > 0:
                cap = min(self.first_phase_max_leapfrog_steps, self.max_leapfrog_steps)
                if independent:
                    settled = settle_chains(
                        logdensity_fn,
                        positions,
                        first_key,
                        first_steps,
                        self.first_phase_max_extensions,
                        cap,
                        self.initial_step_size,
                        self.outlier_threshold,
                        STIFF_RATIO,
                        progress,
                    )
                    states = settled["states"]
                    extensions = settled["extensions"]
                    first_phase_gradients = jnp.mean(settled["gradients"])
                    acc = settled["acceptance"][:, None]
                    info = WarmupTrace(
                        WarmupInfo(acc, jnp.zeros_like(acc)),
                        WarmupAdaptState(settled["step_size"]),
                    )
                    last_acceptance = settled["last_acceptance"]
                else:
                    (states, _), info = adapt(
                        first_key, positions, first_steps, cap, self.initial_step_size
                    )
                    last_acceptance = jnp.mean(
                        info.info.acceptance_rate[-max(first_steps // 4, 1) :], axis=0
                    )
                flagged = outlier_chains(states.logdensity, self.outlier_threshold)
                outliers_first = flagged.sum()
                if independent:
                    # the second phase starts from the healthy chains' tuning
                    healthy = ~flagged
                    step_size = jnp.exp(
                        jnp.nanmedian(
                            jnp.where(healthy, jnp.log(settled["step_sizes"]), jnp.nan)
                        )
                    )
                    initial_imm = jnp.sum(
                        jnp.where(
                            healthy[:, None], settled["inverse_mass_matrices"], 0.0
                        ),
                        axis=0,
                    ) / jnp.maximum(healthy.sum(), 1)
                if self.restart_outliers == "frozen":
                    flagged = flagged & (last_acceptance < FROZEN_ACCEPTANCE)
                carried = states if (independent and within) else states.position
                if self.restart_outliers:
                    # A separate key, so that with nothing flagged the run is
                    # bit-identical. Whole states move, so their log density and
                    # gradient need no recomputing.
                    carried, restarted_mask = restart_outlier_chains(
                        jax.random.fold_in(warmup_key, 1),
                        carried,
                        flagged,
                        self.superchain_size,
                    )
                    restarted = restarted_mask.sum()
                if independent and within:
                    carried_states, positions = carried, carried.position
                else:
                    positions = carried
                traces.append(info)
            (states, parameters), info = adapt(
                second_key,
                positions,
                second_steps,
                self.max_leapfrog_steps,
                step_size,
                initial_imm,
                carried_states,
                progress,
            )
            traces.append(info)
            outliers_final = outlier_chains(
                states.logdensity, self.outlier_threshold
            ).sum()
            kernel = blackjax.dynamic_hmc(logdensity_fn, **parameters)
            _, draws = sample_chains(
                sample_key,
                kernel.step,
                states,
                self.num_samples,
                self.thinning,
                progress,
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
                "first_phase_extensions": extensions,
            }
            warmup_info = (
                jnp.concatenate(
                    [jnp.mean(t.info.acceptance_rate, axis=1) for t in traces]
                ),
                jnp.concatenate([t.adaptation_state.step_size for t in traces]),
                sum(
                    jnp.sum(jnp.mean(t.info.num_integration_steps, axis=1))
                    for t in traces
                )
                + first_phase_gradients,
            )
            return tuned, warmup_info, draws

        try:
            tuned, (warmup_accept, warmup_step_size, warmup_gradients), draws = run(
                warmup_key, sample_key, positions
            )
        finally:
            progress.close()
        positions, accept, divergent, steps = draws
        positions = unflatten_draws(positions)
        # an independent first phase leaves NaN in the trace for unused extensions
        ran = jnp.isfinite(warmup_step_size)
        warmup_accept, warmup_step_size = warmup_accept[ran], warmup_step_size[ran]
        stuck = int(tuned["outliers_at_sampling_start"])
        lagged = int(tuned["outliers_after_first_phase"]) - int(
            tuned["restarted_chains"]
        )
        if lagged > 0 and not stuck and self.restart_outliers is not True:
            warnings.warn(
                f"ChEES: {lagged} of {self.num_chains} chains were far behind the "
                "others after the first warmup phase. They caught up, so the draws are "
                "not affected, but the step size and trajectory were tuned with them "
                "and may be inefficient (seen: 4x more leapfrog steps). Consider a "
                "longer warmup or restart_outliers=True.",
                stacklevel=2,
            )
        if stuck:
            hint = (
                ""
                if self.restart_outliers is True
                else " restart_outliers=True moves such chains onto healthy ones after "
                "the first warmup phase, unless the posterior has a genuine separated "
                "mode."
            )
            warnings.warn(
                f"ChEES: {stuck} of {self.num_chains} chains started sampling with log "
                "density far below the others (threshold "
                f"{self.outlier_threshold} robust sds): they are likely stuck, and the "
                "shared step size was tuned with "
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
