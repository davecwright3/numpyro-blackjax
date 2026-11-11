"""Adaptive tempered SMC for NumPyro models."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from numpyro_blackjax_samplers.kernels import Mutation, hmc_mutation
from numpyro_blackjax_samplers.model import compile_model
from numpyro_blackjax_samplers.results import TemperedSMCResult
from numpyro_blackjax_samplers.smc import step

__all__ = ["TemperedSMC"]


class _History(NamedTuple):
    tempering_schedule: jax.Array
    log_Z_increments: jax.Array
    acceptance_rate: jax.Array
    acceptance_rate_p10: jax.Array
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array


class TemperedSMC:
    """Adaptive tempered sequential Monte Carlo for a NumPyro model.

    Anneals a population of particles from the prior to the posterior and
    returns equally weighted posterior samples together with an estimate of
    the log evidence. Works in NumPyro's unconstrained space.

    The model's latent ``sample`` sites are its prior; observed sites and
    ``numpyro.factor`` sites are its likelihood (see
    :func:`~numpyro_blackjax_samplers.compile_model`).

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites and a proper prior.
    num_particles
        Particles per run.
    metric
        Name of a metric estimator (``"fisher_diag"``, ``"variance_diag"``,
        ``"score_diag"``, ``"dense"``) or a callable
        ``(positions, grads) -> inverse_mass_matrix``. Ignored if ``mutation``
        is given.
    num_mcmc_steps
        HMC sweeps per temperature. Ignored if ``mutation`` is given.
    mutation
        A fully configured :class:`~numpyro_blackjax_samplers.kernels.Mutation`,
        e.g. from :func:`~numpyro_blackjax_samplers.kernels.hmc_mutation`.
    target_ess
        Target effective sample size of each reweighting, as a fraction of
        ``num_particles``. Closer to 1 means more, smaller temperature steps.
    max_steps
        Upper bound on the number of temperature steps (sizes the history
        buffers). A run that hits it is flagged and a warning is raised.
    num_independent_runs
        Number of independent replicate runs, executed together. Replicates
        give the run-to-run scatter of ``log_Z`` and of the posterior.
    batch_size
        If positive, evaluate particles in sequential batches of this size to
        bound peak memory.
    prior_factor_sites
        Names of factor sites that belong to the prior, not the likelihood.
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_particles: int = 4096,
        metric: str | Callable = "fisher_diag",
        num_mcmc_steps: int = 5,
        mutation: Mutation | None = None,
        target_ess: float = 0.9,
        max_steps: int = 500,
        num_independent_runs: int = 1,
        batch_size: int = 0,
        prior_factor_sites: tuple[str, ...] = (),
    ):
        if not 0.0 < target_ess < 1.0:
            raise ValueError("target_ess must be strictly between 0 and 1.")
        self.model = model
        self.num_particles = num_particles
        self.mutation = (
            hmc_mutation(metric, num_mcmc_steps=num_mcmc_steps)
            if mutation is None
            else mutation
        )
        self.target_ess = target_ess
        self.max_steps = max_steps
        self.num_independent_runs = num_independent_runs
        self.batch_size = batch_size
        self.prior_factor_sites = tuple(prior_factor_sites)

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> TemperedSMCResult:
        """Run the sampler. ``model_args`` / ``model_kwargs`` go to the model."""
        compiled = compile_model(
            self.model,
            model_args,
            model_kwargs,
            prior_factor_sites=self.prior_factor_sites,
        )
        num_runs, num_particles = self.num_independent_runs, self.num_particles
        max_steps, batch_size, mutation = self.max_steps, self.batch_size, self.mutation

        prior_key, run_key = jax.random.split(rng_key)
        particles = compiled.sample_prior(prior_key, num_runs * num_particles)
        particles = jax.tree.map(
            lambda x: x.reshape((num_runs, num_particles) + x.shape[1:]), particles
        )

        kernel = step.build_kernel(
            compiled.logprior_fn,
            compiled.loglikelihood_fn,
            mutation,
            target_ess=self.target_ess,
            batch_size=batch_size,
        )

        def run_one(rng_key, particles):
            state = step.init(
                particles,
                compiled.logprior_fn,
                compiled.loglikelihood_fn,
                mutation,
                batch_size,
            )
            dtype = state.loglikelihood.dtype
            nans = jnp.full((max_steps,), jnp.nan, dtype)
            zeros = jnp.zeros((max_steps,), jnp.int32)
            history = _History(nans, nans, nans, nans, nans, zeros, zeros)

            def cond(carry):
                i, state, _, _ = carry
                return (state.tempering_param < 1.0) & (i < max_steps)

            def body(carry):
                i, state, log_Z, history = carry
                state, info = kernel(jax.random.fold_in(rng_key, i), state)
                m = info.mutation_info
                record = _History(
                    state.tempering_param,
                    info.log_evidence_increment,
                    jnp.mean(m.acceptance_rate),
                    jnp.mean(m.acceptance_rate_p10),
                    m.step_size[-1],
                    m.num_integration_steps[-1],
                    jnp.sum(m.num_divergent),
                )
                history = jax.tree.map(
                    lambda buffer, value: buffer.at[i].set(value.astype(buffer.dtype)),
                    history,
                    record,
                )
                return i + 1, state, log_Z + info.log_evidence_increment, history

            num_steps, state, log_Z, history = jax.lax.while_loop(
                cond, body, (0, state, jnp.zeros((), dtype), history)
            )
            return state, log_Z, num_steps, history

        state, log_Z, num_steps, history = jax.jit(jax.vmap(run_one))(
            jax.random.split(run_key, num_runs), particles
        )

        reached_max_steps = state.tempering_param < 1.0
        if bool(jnp.any(reached_max_steps)):
            warnings.warn(
                f"{int(jnp.sum(reached_max_steps))} of {num_runs} run(s) stopped at "
                f"max_steps={max_steps} before reaching lambda = 1; their samples "
                "and log_Z are not for the posterior. Increase max_steps or lower "
                "target_ess.",
                stacklevel=2,
            )

        return TemperedSMCResult(
            particles=state.particles,
            log_Z=log_Z,
            num_steps=num_steps,
            reached_max_steps=reached_max_steps,
            _constrain=compiled.constrain,
            **history._asdict(),
        )
