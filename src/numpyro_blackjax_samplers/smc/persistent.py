"""Persistent sampling for NumPyro models."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from numpyro_blackjax_samplers.kernels import (
    GlobalMove,
    Mutation,
    hmc_mutation,
    resolve_global_move,
)
from numpyro_blackjax_samplers.results import PersistentSMCResult
from numpyro_blackjax_samplers.smc import persistent_step
from numpyro_blackjax_samplers._init import initial_particles
from numpyro_blackjax_samplers._progress import Progress
from numpyro_blackjax_samplers.smc.tempered import _compile

__all__ = ["PersistentSMC"]

_LARGE_BUFFER_BYTES = 2**31


class _History(NamedTuple):
    tempering_schedule: jax.Array
    log_Z_estimates: jax.Array
    ess: jax.Array
    acceptance_rate: jax.Array
    acceptance_rate_p10: jax.Array
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array
    global_acceptance_rate: jax.Array


class PersistentSMC:
    """Adaptive persistent sampling (Karamanis et al. 2025) for a NumPyro model.

    Like :class:`~numpyro_blackjax_samplers.TemperedSMC`, but every iteration
    resamples from the particles of *all* previous iterations, weighted by
    multiple importance sampling. This reuses past likelihood evaluations and
    reduces the resampling noise in mode weights and in ``log Z``. The output
    is a weighted ensemble larger than ``num_particles``.

    Parameters are as for ``TemperedSMC`` except:

    target_ess
        Target effective sample size of the persistent ensemble, as a multiple
        of ``num_particles``. It may exceed 1. Each temperature step is chosen
        to reach this ESS. After reaching ``lambda = 1``, the run continues at
        ``lambda = 1`` until the ensemble's ESS reaches ``target_ess``. Default
        2, the ratio of effective to active particles in pocoMC.
    max_steps
        Upper bound on the number of iterations. It also sizes the particle
        buffer, ``(floor(target_ess) + 1 + max_steps, num_particles, dim)``
        per run, so memory grows with it. ``run`` warns when the buffers of all
        runs together exceed 2 GiB.
    reference
        A NumPyro model to temper *from*. The run goes from the reference
        posterior to the model's posterior, and ``log_Z`` estimates
        ``log(Z_model / Z_reference)``, a log Bayes factor. Both models must
        have the same latent sites and supports. See
        :func:`~numpyro_blackjax_samplers.model.compile_path`. Requires
        ``init``. A run from ``init`` starts with one row. It runs MCMC at
        ``lambda = 0`` until the ensemble reaches ``target_ess``.
    reference_args, reference_kwargs
        Arguments for the reference model; default to the model's.
    init
        Draws from the reference posterior to start from. Pass a previous
        run's result, or a dict of unconstrained particles with leaves
        ``(num_particles, ...)``. If the result has one particle set per run
        and its run count matches, each run starts from its own set, so
        replicates stay independent.
    progress_bar
        Show a tqdm bar per run with the tempering parameter, from 0 to 1, and
        the step count. The compiled loop reports once per temperature step
        through ``jax.debug.callback``. Bars appear after compilation.
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_particles: int = 4096,
        metric: str | Callable = "fisher_diag",
        num_mcmc_steps: int = 5,
        global_move: str | GlobalMove | None = "auto",
        mutation: Mutation | None = None,
        target_ess: float = 2.0,
        max_steps: int = 200,
        num_independent_runs: int = 1,
        batch_size: int = 0,
        prior_factor_sites: tuple[str, ...] = (),
        reference: Callable | None = None,
        reference_args: tuple | None = None,
        reference_kwargs: dict | None = None,
        init: Any = None,
        progress_bar: bool = False,
    ):
        if (reference is None) != (init is None):
            raise ValueError("reference and init must be given together.")
        if not target_ess > 0.0:
            raise ValueError("target_ess must be positive.")
        resolve_global_move(global_move, 0)
        self.model = model
        self.num_particles = num_particles
        self.metric = metric
        self.num_mcmc_steps = num_mcmc_steps
        self.global_move = global_move
        self.mutation = mutation
        self.target_ess = target_ess
        self.max_steps = max_steps
        self.num_independent_runs = num_independent_runs
        self.batch_size = batch_size
        self.prior_factor_sites = tuple(prior_factor_sites)
        self.progress_bar = progress_bar
        self.reference = reference
        self.reference_args = reference_args
        self.reference_kwargs = reference_kwargs
        self.init = init

    def run(self, rng_key: jax.Array, *model_args, **model_kwargs) -> PersistentSMCResult:
        """Run the sampler, passing ``model_args`` and ``model_kwargs`` to the model."""
        compiled = _compile(self, model_args, model_kwargs)
        num_runs, num_particles = self.num_independent_runs, self.num_particles
        max_steps, batch_size, target_ess = self.max_steps, self.batch_size, self.target_ess
        mutation = self.mutation
        if mutation is None:
            mutation = hmc_mutation(
                self.metric,
                num_mcmc_steps=self.num_mcmc_steps,
                global_move=resolve_global_move(self.global_move, compiled.dim),
            )
        num_initial = (
            persistent_step.num_initial_rows(target_ess) if self.init is None else 1
        )

        itemsize = max(
            np.dtype(jnp.asarray(x).dtype).itemsize for x in jax.tree.leaves(compiled.prototype)
        )
        buffer_bytes = (
            num_runs * (num_initial + max_steps) * num_particles * compiled.dim * itemsize
        )
        if buffer_bytes > _LARGE_BUFFER_BYTES:
            warnings.warn(
                f"PersistentSMC will buffer {buffer_bytes / 2**30:.1f} GiB of particle "
                "positions (runs x (max_steps + initial rows) x particles x dim). "
                "Lower max_steps or num_particles if this does not fit.",
                stacklevel=2,
            )

        prior_key, run_key = jax.random.split(rng_key)
        if self.init is None:
            particles = compiled.sample_prior(
                prior_key, num_runs * num_initial * num_particles
            )
            particles = jax.tree.map(
                lambda x: x.reshape((num_runs, num_initial * num_particles) + x.shape[1:]),
                particles,
            )
        else:
            particles = initial_particles(self.init, prior_key, num_runs, num_particles)
        kernel = persistent_step.build_kernel(
            compiled.logprior_fn,
            compiled.loglikelihood_fn,
            mutation,
            target_ess=target_ess,
            batch_size=batch_size,
            tempered_logdensity_fn=compiled.tempered_logdensity_fn,
        )

        progress = Progress(self.progress_bar)

        def run_one(rng_key, particles, run_index):
            state = persistent_step.init(
                particles,
                compiled.loglikelihood_fn,
                compiled.logprior_fn,
                mutation,
                num_initial_rows=num_initial,
                max_steps=max_steps,
                batch_size=batch_size,
            )
            dtype = state.loglikelihood.dtype
            nans = jnp.full((max_steps,), jnp.nan, dtype)
            zeros = jnp.zeros((max_steps,), jnp.int32)
            history = _History(nans, nans, nans, nans, nans, nans, zeros, zeros, nans)
            target = jnp.asarray(target_ess * num_particles, dtype)

            def cond(carry):
                i, state, ess_after, _ = carry
                done = (state.tempering_param >= 1.0) & (ess_after >= target)
                return (~done) & (i < max_steps)

            def body(carry):
                i, state, _, history = carry
                state, info = kernel(jax.random.fold_in(rng_key, i), state)
                m = info.mutation_info
                progress.tempering(
                    "PersistentSMC", run_index, i, info.tempering_param,
                    ess=info.ess, accept=jnp.mean(m.acceptance_rate),
                )
                record = _History(
                    info.tempering_param,
                    info.log_Z,
                    info.ess,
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
                return i + 1, state, info.ess_after, history

            num_steps, state, _, history = jax.lax.while_loop(
                cond, body, (0, state, jnp.zeros((), dtype), history)
            )
            lw = persistent_step.log_weights(state, jnp.ones((), dtype))
            log_total = logsumexp(lw)
            log_Z = (
                log_total
                - jnp.log((state.num_rows * num_particles).astype(dtype))
                + state.centre
            )
            return state, lw - log_total, log_Z, num_steps, history

        try:
            state, log_weights, log_Z, num_steps, history = jax.jit(jax.vmap(run_one))(
                jax.random.split(run_key, num_runs), particles, jnp.arange(num_runs)
            )
        finally:
            progress.close()

        reached_max_steps = state.tempering_schedule[
            jnp.arange(num_runs), state.num_rows - 1
        ] < 1.0
        if bool(jnp.any(reached_max_steps)):
            warnings.warn(
                f"{int(jnp.sum(reached_max_steps))} of {num_runs} run(s) stopped at "
                f"max_steps={max_steps} before reaching lambda = 1. Their samples "
                "and log_Z are not for the posterior. Increase max_steps or lower "
                "target_ess.",
                stacklevel=2,
            )

        return PersistentSMCResult(
            positions=state.positions,
            log_weights=log_weights,
            num_rows=state.num_rows,
            num_particles=num_particles,
            log_Z=log_Z,
            num_steps=num_steps,
            reached_max_steps=reached_max_steps,
            _constrain=compiled.constrain,
            **history._asdict(),
        )
