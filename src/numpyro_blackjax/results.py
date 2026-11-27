"""Result containers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

__all__ = ["MCMCResult", "TemperedSMCHistory", "TemperedSMCResult"]


class TemperedSMCHistory(NamedTuple):
    """Per-step diagnostics of :class:`TemperedSMC` runs.

    Each array has shape ``(num_runs, max_steps)`` and is padded beyond
    ``num_steps`` (NaN for floats, 0 for integers).

    Attributes
    ----------
    tempering_schedule
        The tempering parameter after each step.
    log_Z_increments
        Per-step contributions to ``log_Z``.
    acceptance_rate, acceptance_rate_p10
        Mean and 10th percentile (over particles) of the inner-kernel
        acceptance rate, averaged over the MCMC sweeps of each step.
    step_size, num_integration_steps
        Inner-kernel tuning at the last sweep of each step.
    num_divergent
        Divergent transitions per step, summed over particles and sweeps.
    global_acceptance_rate
        Acceptance rate of the global move per step, averaged over particles
        and sweeps (NaN without a global move).
    """

    tempering_schedule: jax.Array
    log_Z_increments: jax.Array
    acceptance_rate: jax.Array
    acceptance_rate_p10: jax.Array
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array
    global_acceptance_rate: jax.Array


@dataclasses.dataclass(frozen=True)
class TemperedSMCResult:
    """Output of :meth:`TemperedSMC.run`.

    Every array has a leading axis of length ``num_independent_runs``.

    Attributes
    ----------
    particles
        Final particles in unconstrained space, keyed by site, with leaves of
        shape ``(num_runs, num_particles, ...)``. They are equally weighted.
    log_Z
        Log evidence estimate of each run.
    num_steps
        Number of temperature steps each run took.
    reached_max_steps
        True for runs that stopped at ``max_steps`` before reaching
        ``lambda = 1``. Their samples and ``log_Z`` are not for the posterior.
    history
        Per-step diagnostics: a :class:`TemperedSMCHistory` with arrays of
        shape ``(num_runs, max_steps)``, for example
        ``history.acceptance_rate``.
    model, model_args, model_kwargs
        The model and the arguments ``run`` passed to it, for
        :meth:`to_arviz_adapter`.
    """

    particles: Any
    log_Z: jax.Array
    num_steps: jax.Array
    reached_max_steps: jax.Array
    history: TemperedSMCHistory
    _constrain: Callable = dataclasses.field(repr=False)
    model: Callable | None = dataclasses.field(default=None, repr=False)
    model_args: tuple = dataclasses.field(default=(), repr=False)
    model_kwargs: dict = dataclasses.field(default_factory=dict, repr=False)

    @property
    def num_runs(self) -> int:
        return self.log_Z.shape[0]

    @property
    def log_Z_mean(self) -> jax.Array:
        r"""Combined estimate :math:`\log \tfrac1R \sum_r \hat Z_r`.

        Apart from adaptation effects, each run's :math:`\hat Z_r` is unbiased
        for the evidence, so runs are averaged in :math:`Z`, not in :math:`\log Z`.
        """
        return logsumexp(self.log_Z) - jnp.log(self.num_runs)

    @property
    def log_Z_std(self) -> jax.Array:
        """Standard deviation of ``log_Z`` across runs, or NaN for a single run.

        It measures the scatter between runs only. It cannot reveal a mode that
        every run missed.
        """
        if self.num_runs < 2:
            return jnp.asarray(jnp.nan)
        return jnp.std(self.log_Z, ddof=1)

    def get_samples(self, run: int | None = None) -> dict[str, jax.Array]:
        """Posterior samples in constrained space, including deterministic sites.

        The returned dict can be passed to
        ``numpyro.infer.Predictive(model, posterior_samples=...)``.

        Parameters
        ----------
        run
            Index of the independent run to return. ``None`` pools all runs.
        """
        if run is None:
            particles = jax.tree.map(
                lambda x: x.reshape((-1,) + x.shape[2:]), self.particles
            )
        else:
            particles = jax.tree.map(lambda x: x[run], self.particles)
        return self._constrain(particles)

    def to_arviz_adapter(self, run: int | None = None):
        """An adapter for ``arviz.from_numpyro``, with one ``sample`` dim.

        The draws are those of ``get_samples(run)``: all runs pooled, or run
        ``run``. Use it as ``arviz.from_numpyro(result.to_arviz_adapter(), ...)``.

        Raises
        ------
        ValueError
            If a selected run reached ``max_steps``, so its particles are not
            posterior draws.
        """
        from numpyro_blackjax._arviz import ResultAdapter

        stopped = np.asarray(self.reached_max_steps)
        runs = range(self.num_runs) if run is None else [run]
        stopped_runs = [r for r in runs if stopped[r]]
        if stopped_runs:
            raise ValueError(
                f"Run(s) {stopped_runs} stopped at max_steps before reaching "
                "lambda = 1, so their particles are not posterior draws. Pass run= "
                "to export a run that finished, or rerun with a larger max_steps."
            )
        return ResultAdapter(self, self.get_samples(run), ["sample"])


@dataclasses.dataclass(frozen=True)
class MCMCResult:
    """Output of the ensemble MCMC samplers.

    The samplers are :class:`~numpyro_blackjax.ChEES` and
    :class:`~numpyro_blackjax.AdjustedMCLMC`.

    Per-draw arrays have shape ``(num_chains, num_samples)``. With thinning,
    one draw summarises ``thinning`` transitions.

    Attributes
    ----------
    positions
        Draws in unconstrained space, keyed by site, with leaves of shape
        ``(num_chains, num_samples, ...)``.
    acceptance_rate
        Mean Metropolis acceptance probability of the transitions behind each
        draw.
    is_divergent
        True if any transition behind the draw was divergent.
    num_integration_steps
        Integration steps, one gradient evaluation each, spent on each draw.
    parameters
        The tuned kernel parameters from the warmup, such as the step size,
        trajectory length and inverse mass matrix. The keys depend on the
        sampler.
    warmup_acceptance_rate
        Mean acceptance probability over chains at each warmup step. It is
        NaN during the trajectory-length pilot of ``AdjustedMCLMC``.
    warmup_step_size
        Step size at each warmup step.
    num_warmup_gradients
        Gradient evaluations per chain during warmup, averaged over chains.
    superchain_size
        Chains per superchain when the sampler ran with ``superchains``, else
        None; see :attr:`superchain_ids`.
    extra_fields
        The per-draw stats requested with the sampler's ``extra_fields``, each
        of shape ``(num_chains, num_samples)``. Empty by default.
    model, model_args, model_kwargs
        The model and the arguments ``run`` passed to it, for
        :meth:`to_arviz_adapter`.
    """

    positions: Any
    acceptance_rate: jax.Array
    is_divergent: jax.Array
    num_integration_steps: jax.Array
    parameters: dict
    warmup_acceptance_rate: jax.Array
    warmup_step_size: jax.Array
    _constrain: Callable = dataclasses.field(repr=False)
    num_warmup_gradients: Any = None
    superchain_size: int | None = None
    extra_fields: dict = dataclasses.field(default_factory=dict)
    model: Callable | None = dataclasses.field(default=None, repr=False)
    model_args: tuple = dataclasses.field(default=(), repr=False)
    model_kwargs: dict = dataclasses.field(default_factory=dict, repr=False)

    @property
    def num_chains(self) -> int:
        return self.acceptance_rate.shape[0]

    @property
    def num_samples(self) -> int:
        return self.acceptance_rate.shape[1]

    @property
    def num_divergent(self) -> jax.Array:
        return jnp.sum(self.is_divergent)

    @property
    def superchain_ids(self) -> np.ndarray | None:
        """Superchain index of each chain, or None without superchains.

        The chains of a superchain start at the same point. Use the ids for
        nested R-hat, for example
        ``arviz.rhat_nested(result.get_samples(group_by_chain=True),
        superchain_ids=result.superchain_ids)``.
        """
        if self.superchain_size is None:
            return None
        return np.arange(self.num_chains) // self.superchain_size

    def get_samples(self, group_by_chain: bool = False) -> dict[str, jax.Array]:
        """Draws in constrained space, including deterministic sites.

        Leaves have shape ``(num_chains * num_samples, ...)``, or
        ``(num_chains, num_samples, ...)`` with ``group_by_chain=True``. The
        flat form can be passed to
        ``numpyro.infer.Predictive(model, posterior_samples=...)``.
        """
        flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), self.positions)
        samples = self._constrain(flat)
        if not group_by_chain:
            return samples
        shape = (self.num_chains, self.num_samples)
        return jax.tree.map(lambda x: x.reshape(shape + x.shape[1:]), samples)

    def to_arviz_adapter(self):
        """An adapter for ``arviz.from_numpyro``.

        Use it as ``arviz.from_numpyro(result.to_arviz_adapter(), ...)``; every
        keyword of ``from_numpyro`` works, such as ``log_likelihood=True``. The
        sample stats are ``acceptance_rate``, ``diverging``, ``n_steps`` and the
        recorded :attr:`extra_fields`.
        """
        from numpyro_blackjax._arviz import ResultAdapter

        # ArviZ's names; never "num_steps", which ArviZ turns into a NUTS tree depth
        stats = {
            "acceptance_rate": self.acceptance_rate,
            "diverging": self.is_divergent,
            "n_steps": self.num_integration_steps,
            **self.extra_fields,
        }
        samples = self.get_samples(group_by_chain=True)
        return ResultAdapter(self, samples, ["chain", "draw"], stats)

    def summary(self, sites=None, prob: float = 0.9) -> dict:
        """Return ``numpyro.diagnostics.summary`` of the constrained draws.

        The summary has the mean, sd, quantiles, split-chain effective sample
        size ``n_eff`` and ``r_hat`` of each site. ``sites`` restricts it to
        the given sites.
        """
        from numpyro.diagnostics import summary

        samples = self.get_samples(group_by_chain=True)
        if sites is not None:
            samples = {k: samples[k] for k in sites}
        return summary(samples, prob=prob, group_by_chain=True)

    def print_summary(self, sites=None, prob: float = 0.9) -> None:
        """Print the summary table and the number of divergences.

        The table is the one ``numpyro.infer.MCMC.print_summary`` prints.
        """
        from numpyro.diagnostics import print_summary

        samples = self.get_samples(group_by_chain=True)
        if sites is not None:
            samples = {k: samples[k] for k in sites}
        print_summary(samples, prob=prob, group_by_chain=True)
        print(f"Number of divergences: {int(self.num_divergent)}")
