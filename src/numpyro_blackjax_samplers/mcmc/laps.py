"""LAPS: late-adjusted parallel sampler (ensemble MCLMC)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.sharding import Mesh

from numpyro_blackjax_samplers.mcmc._run import compile_for_mcmc, starting_positions
from numpyro_blackjax_samplers.results import EnsembleResult

__all__ = ["LAPS"]


class LAPS:
    """LAPS (Robnik et al. 2026, arXiv:2601.16696) on a NumPyro model.

    Many chains run in lockstep in two phases. Phase 1 is unadjusted
    microcanonical Langevin dynamics (MCLMC), with the step size and
    trajectory length tuned from the ensemble. It runs until the ensemble's
    equipartition diagnostic reports convergence, or for ``num_burn_in``
    steps. Phase 2 is Metropolis-adjusted MCLMC with a diagonal metric from
    the ensemble variance, which removes the bias of phase 1. The draws are
    the chains' final states, one per chain, so use many chains. The paper
    suggests at least 128-256, and 1000s on a GPU. The class wraps
    :func:`blackjax.adaptation.laps.laps`.

    LAPS is experimental. On this package's CPU benchmarks LAPS spent
    2200-3000 gradients per chain for its one draw per chain, while ChEES
    chains of similar length gave hundreds of effective samples each. LAPS
    has not been tested on a GPU. A separate benchmark found that LAPS
    reaches moderate ensemble accuracy from a poor start in fewer gradients
    per chain than ChEES. That benchmark measures convergence speed, not cost
    per draw. On GPUs with float32, set
    ``jax.config.update("jax_default_matmul_precision", "highest")``. TF32
    matrix products biased every sampler tested on an ill-conditioned target.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites and at least two
        unconstrained dimensions. Microcanonical dynamics is degenerate in one
        dimension.
    num_chains
        Number of chains, which is also the number of draws. Must be divisible
        by the number of devices.
    num_burn_in
        Maximum number of phase-1 steps, one gradient each. With
        ``early_stop``, phase 1 stops when converged, but not before 20% of
        this number. Phase 1 has no preconditioning, since Blackjax uses an
        identity metric there, so posteriors with very different scales need
        more steps. A 204-D hierarchical regression with scales from 0.01 to 1
        needed about 5000. ``run`` warns when phase 2's acceptance ends
        below half its target, a sign that phase 1 had not converged.
    num_gradients
        Phase-2 gradient budget per chain. Phase 2 makes
        ``num_gradients // (gradients_per_step * steps_per_sample)`` adjusted
        transitions. The step size is tuned to the acceptance target during
        the first half.
    steps_per_sample
        Integration steps per adjusted transition.
    early_stop
        Stop phase 1 once the ensemble has converged.
    diagonal_preconditioning
        Use a diagonal metric from the ensemble variance in phase 2.
    target_acceptance_rate
        Phase-2 acceptance target. ``None`` uses Blackjax's default, which is
        0.7 up to 200 dimensions and 0.9 above.
    devices
        Devices to spread the chains over. The default is all of
        ``jax.devices()``.
    init
        Where the chains start. ``"uniform"`` (default) draws uniformly in
        ``(-2, 2)`` in unconstrained space, NumPyro's default for NUTS.

        Other choices:

        - ``"prior"``: prior draws.
        - ``"pathfinder"``: draws from Pathfinder runs (Zhang et al. 2022)
          started uniformly, up to 8 paths. The
          Pathfinder Gaussian sits near the posterior mode. It fixed stuck
          chains on a 24-D hierarchical model, whose mode is in the bulk. On
          a 4298-D PTA noise model the mode is hundreds of posterior sds out
          in some red-noise parameters, and ChEES collapsed.
        - ``"advi"``: fits NumPyro's ``AutoDiagonalNormal`` guide by SVI and
          draws the starting points from it. The ELBO keeps the guide near
          the bulk of the posterior, not at the mode. Any NumPyro autoguide
          class or instance, such as
          ``AutoLowRankMultivariateNormal``, is fitted the same way. This is
          the ChEES default.
        - draws from a previous SMC, MCMC or ensemble result, or a dict of
          unconstrained positions with leaves ``(n, ...)``.
    prior_factor_sites
        Factor sites that belong to the prior (see :func:`compile_model`).
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_chains: int = 2048,
        num_burn_in: int = 1000,
        num_gradients: int = 10000,
        steps_per_sample: int = 15,
        early_stop: bool = True,
        diagonal_preconditioning: bool = True,
        target_acceptance_rate: float | None = None,
        devices: list | None = None,
        init: Any = "uniform",
        prior_factor_sites: tuple[str, ...] = (),
    ):
        self.model = model
        self.num_chains = num_chains
        self.num_burn_in = num_burn_in
        self.num_gradients = num_gradients
        self.steps_per_sample = steps_per_sample
        self.early_stop = early_stop
        self.diagonal_preconditioning = diagonal_preconditioning
        self.target_acceptance_rate = target_acceptance_rate
        self.devices = devices
        self.init = init
        self.prior_factor_sites = tuple(prior_factor_sites)

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> EnsembleResult:
        """Run both phases. ``model_args`` / ``model_kwargs`` go to the model."""
        from blackjax.adaptation.laps import laps

        compiled, logdensity_fn = compile_for_mcmc(
            self.model, model_args, model_kwargs, self.prior_factor_sites
        )
        flat_prototype, unravel = ravel_pytree(compiled.prototype)
        ndims = flat_prototype.size
        if ndims < 2:
            # Microcanonical dynamics keeps |velocity| = 1; in one dimension it
            # can only be +-1, and the chains stop moving (seen: step size
            # 1e-42, posterior equal to the starting distribution).
            raise ValueError(
                "LAPS needs at least 2 unconstrained dimensions; use ChEES for "
                "one-dimensional models."
            )
        devices = jax.devices() if self.devices is None else list(self.devices)
        if self.num_chains % len(devices):
            raise ValueError(
                f"num_chains ({self.num_chains}) must be divisible by the number of "
                f"devices ({len(devices)})."
            )
        mesh = Mesh(np.array(devices), ("chains",))

        init_key, run_key = jax.random.split(rng_key)
        if isinstance(self.init, str) and self.init == "uniform":

            def sample_init(key):
                return jax.random.uniform(
                    key, (ndims,), flat_prototype.dtype, minval=-2.0, maxval=2.0
                )

        else:
            # A pool with one starting point per chain. LAPS's sample_init gets
            # only a key, so each chain picks a pool member at random.
            pool = jax.vmap(lambda p: ravel_pytree(p)[0])(
                starting_positions(
                    compiled, self.init, init_key, self.num_chains, None, logdensity_fn,
                    (self.model, model_args, model_kwargs),
                )
            )

            def sample_init(key):
                return pool[jax.random.randint(key, (), 0, pool.shape[0])]

        def flat_logdensity(x):
            return logdensity_fn(unravel(x))

        info, gradients_per_step, target_acceptance, state = laps(
            flat_logdensity,
            sample_init,
            ndims,
            num_steps1=self.num_burn_in,
            num_steps2=self.num_gradients,
            num_chains=self.num_chains,
            mesh=mesh,
            rng_key=run_key,
            early_stop=self.early_stop,
            diagonal_preconditioning=self.diagonal_preconditioning,
            steps_per_sample=self.steps_per_sample,
            acc_prob=self.target_acceptance_rate,
            diagnostics=True,
        )
        diagnostics = {
            phase: {k: np.asarray(v) for k, v in info[phase].items() if np.ndim(v) > 0}
            for phase in ("phase_1", "phase_2")
        }
        burn_in_steps = len(diagnostics["phase_1"]["step_size"])
        adjusted = len(diagnostics["phase_2"]["step_size"])
        phase_2 = diagnostics["phase_2"]
        parameters = {
            "step_size": float(phase_2["step_size"][-1]),
            "steps_per_sample": int(phase_2["steps_per_sample"][-1]),
            "trajectory_length": float(phase_2["L"][-1]),
            "target_acceptance_rate": float(target_acceptance),
            "burn_in_steps": burn_in_steps,
            # Blackjax's criterion is strict. Accurate runs often use the whole
            # budget, so a full-length phase 1 alone does not signal failure.
            "burn_in_stopped_early": burn_in_steps < self.num_burn_in,
            "adjusted_transitions": adjusted,
        }
        num_gradients = burn_in_steps + adjusted * int(gradients_per_step) * self.steps_per_sample
        final_acceptance = float(phase_2["acc_prob"][-1])
        if final_acceptance < 0.5 * float(target_acceptance):
            # On a 204-D hierarchical regression with 1000 burn-in steps, the
            # acceptance was 0.14 and the posterior sd was off by 2x. 5000
            # steps fixed it.
            warnings.warn(
                f"LAPS phase 2 ended at acceptance {final_acceptance:.2f} (target "
                f"{float(target_acceptance):.2f}): phase 1 probably did not converge "
                "and the draws are unreliable. Increase num_burn_in.",
                stacklevel=2,
            )
        positions = jax.vmap(unravel)(state.position)
        return EnsembleResult(
            positions=positions,
            parameters=parameters,
            num_gradients=num_gradients,
            diagnostics=diagnostics,
            _constrain=compiled.constrain,
        )
