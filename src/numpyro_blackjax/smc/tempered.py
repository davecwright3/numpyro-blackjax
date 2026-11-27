"""Adaptive tempered SMC for NumPyro models."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from numpyro_blackjax._init import initial_particles
from numpyro_blackjax._progress import Progress
from numpyro_blackjax.kernels import (
    Mutation,
    hmc_mutation,
)
from numpyro_blackjax.model import ModelCall, compile_model, compile_path
from numpyro_blackjax.results import TemperedSMCHistory, TemperedSMCResult
from numpyro_blackjax.smc import step

__all__ = ["TemperedSMC"]


def _compile(sampler, model_args, model_kwargs):
    """Compile the model, or the path from ``sampler.reference`` to it."""
    if sampler.reference is None:
        return compile_model(
            sampler.model,
            model_args,
            model_kwargs,
        )
    return compile_path(
        sampler.model,
        sampler.reference,
        model_args,
        model_kwargs,
        sampler.reference_args,
        sampler.reference_kwargs,
    )


class TemperedSMC:
    """Adaptive tempered sequential Monte Carlo for a NumPyro model.

    The sampler anneals a population of particles from the prior to the
    posterior. It returns equally weighted posterior samples and an estimate
    of the log evidence. It works in NumPyro's unconstrained space.

    The model's latent ``sample`` sites are its prior. Observed sites and
    ``numpyro.factor`` sites are its likelihood. See
    :func:`~numpyro_blackjax.compile_model`.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites and a proper prior.
    num_particles
        Particles per run.
    mutation
        The move applied to the particles at each temperature: a
        :class:`~numpyro_blackjax.kernels.Mutation`. The default is
        ``hmc_mutation()``: HMC with a diagonal Fisher metric, 5 sweeps, and
        a Gaussian-mixture global move on models with at most 32 dimensions.
        Pass ``hmc_mutation(...)`` to choose the metric (for example
        ``hmc_mutation("dense")``), the number of sweeps or the global move;
        see :func:`~numpyro_blackjax.kernels.hmc_mutation`.
    target_ess
        Target effective sample size of each reweighting, as a fraction of the
        particles with nonzero likelihood. Must be strictly between 0 and 1.
        Values closer to 1 give more, smaller temperature steps.
    max_steps
        Upper bound on the number of temperature steps. It also sets the
        length of the history buffers. A run that reaches it is flagged in
        ``reached_max_steps``, and ``run`` warns.
    num_independent_runs
        Number of independent replicate runs, vectorised together. Replicates
        give the run-to-run scatter of ``log_Z`` and of the posterior.
    batch_size
        If positive, evaluate particles in sequential batches of this size to
        bound peak memory.
    reference
        A NumPyro model to temper *from*. The run goes from the reference
        posterior to the model's posterior, and ``log_Z`` estimates
        ``log(Z_model / Z_reference)``, a log Bayes factor. Both models must
        have the same shape and support for the latent sites they share, and
        may differ in the others. Starting points may lack the sites only the
        model has: they are drawn from the model's prior given the other sites,
        or ``ValueError`` if that prior cannot be sampled. See
        :func:`~numpyro_blackjax.model.compile_path`.
    reference_args, reference_kwargs
        Arguments for the reference model. They default to the model's.
    init
        Draws from the reference posterior to start from: a
        :class:`TemperedSMCResult`, an ``MCMCResult``, a
        ``NestedSamplingResult``, or a dict of unconstrained particles keyed
        by site with leaves ``(num_particles, ...)``. If ``init`` has one
        particle set per run and the run counts match, each run starts from its
        own set, so replicates stay independent. Otherwise the sets are pooled.
        A set of the wrong size is subsampled, or resampled with replacement if
        it is too small.
    progress_bar
        Show a tqdm bar per run with the tempering parameter, from 0 to 1, and
        the step count. The compiled loop reports once per temperature step
        through ``jax.debug.callback``. Bars appear after compilation.

    Raises
    ------
    ValueError
        If only one of ``reference`` and ``init`` is given, or if
        ``target_ess`` is not strictly between 0 and 1.
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_particles: int = 4096,
        mutation: Mutation | None = None,
        target_ess: float = 0.9,
        max_steps: int = 500,
        num_independent_runs: int = 1,
        batch_size: int = 0,
        reference: Callable | None = None,
        reference_args: tuple | None = None,
        reference_kwargs: dict | None = None,
        init: Any = None,
        progress_bar: bool = False,
    ):
        if (reference is None) != (init is None):
            raise ValueError("reference and init must be given together.")
        if not 0.0 < target_ess < 1.0:
            raise ValueError("target_ess must be strictly between 0 and 1.")
        self.model = model
        self.num_particles = num_particles
        self.mutation = hmc_mutation() if mutation is None else mutation
        self.target_ess = target_ess
        self.max_steps = max_steps
        self.num_independent_runs = num_independent_runs
        self.batch_size = batch_size
        self.progress_bar = progress_bar
        self.reference = reference
        self.reference_args = reference_args
        self.reference_kwargs = reference_kwargs
        self.init = init

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> TemperedSMCResult:
        """Run the sampler, passing ``model_args`` and ``model_kwargs`` to the model.

        Returns a :class:`TemperedSMCResult`. Warns if a run stops at
        ``max_steps`` before reaching the posterior.
        """
        compiled = _compile(self, model_args, model_kwargs)
        num_runs, num_particles = self.num_independent_runs, self.num_particles
        max_steps, batch_size = self.max_steps, self.batch_size
        mutation = self.mutation

        prior_key, run_key = jax.random.split(rng_key)
        if self.init is None:
            particles = compiled.sample_prior(prior_key, num_runs * num_particles)
            particles = jax.tree.map(
                lambda x: x.reshape((num_runs, num_particles) + x.shape[1:]), particles
            )
        else:
            particles = initial_particles(self.init, prior_key, num_runs, num_particles)
            # Sites only the model has (starting points from the reference
            # lack them) are drawn from the model's prior given the others.
            flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), particles)
            flat = compiled.complete_fn(jax.random.fold_in(prior_key, 1), flat)
            particles = jax.tree.map(
                lambda x: x.reshape((num_runs, num_particles) + x.shape[1:]), flat
            )

        kernel = step.build_kernel(
            compiled.logprior_fn,
            compiled.loglikelihood_fn,
            mutation,
            target_ess=self.target_ess,
            batch_size=batch_size,
            tempered_logdensity_fn=compiled.tempered_logdensity_fn,
        )

        progress = Progress(self.progress_bar)

        def run_one(rng_key, particles, run_index):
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
            history = TemperedSMCHistory(
                nans, nans, nans, nans, nans, zeros, zeros, nans
            )

            def cond(carry):
                i, state, _, _ = carry
                return (state.tempering_param < 1.0) & (i < max_steps)

            def body(carry):
                i, state, log_Z, history = carry
                state, info = kernel(jax.random.fold_in(rng_key, i), state)
                m = info.mutation_info
                progress.tempering(
                    "TemperedSMC",
                    run_index,
                    i,
                    state.tempering_param,
                    accept=jnp.mean(m.acceptance_rate),
                )
                record = TemperedSMCHistory(
                    state.tempering_param,
                    info.log_evidence_increment,
                    jnp.mean(m.acceptance_rate),
                    jnp.mean(m.acceptance_rate_p10),
                    m.step_size[-1],
                    m.num_integration_steps[-1],
                    jnp.sum(m.num_divergent),
                    jnp.mean(m.global_acceptance_rate),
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

        try:
            state, log_Z, num_steps, history = jax.jit(jax.vmap(run_one))(
                jax.random.split(run_key, num_runs), particles, jnp.arange(num_runs)
            )
        finally:
            progress.close()

        reached_max_steps = state.tempering_param < 1.0
        if bool(jnp.any(reached_max_steps)):
            warnings.warn(
                f"{int(jnp.sum(reached_max_steps))} of {num_runs} run(s) stopped at "
                f"max_steps={max_steps} before reaching lambda = 1. Their samples "
                "and log_Z are not for the posterior. Increase max_steps or lower "
                "target_ess.",
                stacklevel=2,
            )

        return TemperedSMCResult(
            particles=state.particles,
            log_Z=log_Z,
            num_steps=num_steps,
            reached_max_steps=reached_max_steps,
            history=history,
            _constrain=compiled.constrain,
            model_call=ModelCall(self.model, model_args, model_kwargs),
        )
