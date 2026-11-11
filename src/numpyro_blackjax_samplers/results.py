"""Result containers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ["TemperedSMCResult"]


@dataclasses.dataclass(frozen=True)
class TemperedSMCResult:
    """Output of :meth:`TemperedSMC.run`.

    Every array has a leading axis of length ``num_independent_runs``.
    Per-step histories have a second axis of length ``max_steps`` and are
    padded (NaN for floats, 0 for integers) beyond ``num_steps``.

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
    """

    particles: Any
    log_Z: jax.Array
    num_steps: jax.Array
    reached_max_steps: jax.Array
    tempering_schedule: jax.Array
    log_Z_increments: jax.Array
    acceptance_rate: jax.Array
    acceptance_rate_p10: jax.Array
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array
    _constrain: Callable = dataclasses.field(repr=False)

    @property
    def num_runs(self) -> int:
        return self.log_Z.shape[0]

    @property
    def log_Z_mean(self) -> jax.Array:
        r"""Combined estimate :math:`\log \tfrac1R \sum_r \hat Z_r`.

        Each run's :math:`\hat Z_r` is (up to adaptation effects) unbiased for
        the evidence, so runs are averaged in :math:`Z`, not in :math:`\log Z`.
        """
        return logsumexp(self.log_Z) - jnp.log(self.num_runs)

    @property
    def log_Z_std(self) -> jax.Array:
        """Standard deviation of ``log_Z`` across runs (NaN for a single run).

        This measures run-to-run scatter only. It cannot reveal a mode that
        every run missed.
        """
        if self.num_runs < 2:
            return jnp.asarray(jnp.nan)
        return jnp.std(self.log_Z, ddof=1)

    def get_samples(self, run: int | None = None) -> dict[str, jax.Array]:
        """Posterior samples in constrained space, including deterministic sites.

        Parameters
        ----------
        run
            Index of the independent run to return. ``None`` pools all runs.

        The returned dict can be passed to
        ``numpyro.infer.Predictive(model, posterior_samples=...)``.
        """
        if run is None:
            particles = jax.tree.map(
                lambda x: x.reshape((-1,) + x.shape[2:]), self.particles
            )
        else:
            particles = jax.tree.map(lambda x: x[run], self.particles)
        return self._constrain(particles)
