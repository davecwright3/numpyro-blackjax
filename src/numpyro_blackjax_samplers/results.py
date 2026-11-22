"""Result containers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ["PersistentSMCResult", "TemperedSMCResult"]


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
    global_acceptance_rate
        Acceptance rate of the global move per step, averaged over particles
        and sweeps (NaN without a global move).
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
    global_acceptance_rate: jax.Array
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


@dataclasses.dataclass(frozen=True)
class PersistentSMCResult:
    """Output of :meth:`PersistentSMC.run`.

    Every array has a leading axis of length ``num_independent_runs``.
    Per-step histories have a second axis of length ``max_steps`` and are
    padded beyond ``num_steps``.

    Attributes
    ----------
    positions
        Every stored particle in unconstrained space, keyed by site, with
        leaves of shape ``(num_runs, num_rows_max, num_particles, ...)``.
        Only the first ``num_rows`` rows of each run are used.
    log_weights
        Normalised log posterior weights of the stored particles, shape
        ``(num_runs, num_rows_max, num_particles)``; ``-inf`` for unused rows.
    num_rows
        Rows filled in each run: the initial prior batches plus one per step.
    log_Z
        Log evidence estimate of each run (Eq. 16 of Karamanis et al. at
        ``lambda = 1``, over all stored particles).
    tempering_schedule, log_Z_estimates, ess
        Per step: the temperature, the evidence estimate at that temperature,
        and the effective sample size of the resampling weights.
    acceptance_rate, acceptance_rate_p10, step_size, num_integration_steps,
    num_divergent, global_acceptance_rate
        As for :class:`TemperedSMCResult`.
    """

    positions: Any
    log_weights: jax.Array
    num_rows: jax.Array
    num_particles: int
    log_Z: jax.Array
    num_steps: jax.Array
    reached_max_steps: jax.Array
    tempering_schedule: jax.Array
    log_Z_estimates: jax.Array
    ess: jax.Array
    acceptance_rate: jax.Array
    acceptance_rate_p10: jax.Array
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array
    global_acceptance_rate: jax.Array
    _constrain: Callable = dataclasses.field(repr=False)

    @property
    def num_runs(self) -> int:
        return self.log_Z.shape[0]

    @property
    def log_Z_mean(self) -> jax.Array:
        """Combined estimate, averaging the runs in Z (see TemperedSMCResult)."""
        return logsumexp(self.log_Z) - jnp.log(self.num_runs)

    @property
    def log_Z_std(self) -> jax.Array:
        """Standard deviation of ``log_Z`` across runs (NaN for a single run)."""
        if self.num_runs < 2:
            return jnp.asarray(jnp.nan)
        return jnp.std(self.log_Z, ddof=1)

    @property
    def final_ess(self) -> jax.Array:
        """Effective sample size of each run's weighted posterior ensemble."""
        return jnp.exp(-logsumexp(2 * self.log_weights, axis=(1, 2)))

    def _flat(self, run: int):
        n = int(self.num_rows[run]) * self.num_particles
        positions = jax.tree.map(
            lambda x: x[run].reshape((-1,) + x.shape[3:])[:n], self.positions
        )
        return positions, self.log_weights[run].reshape(-1)[:n]

    def weighted_samples(self, run: int = 0) -> tuple[dict[str, jax.Array], jax.Array]:
        """All stored particles of one run, constrained, with their normalised
        log weights."""
        positions, log_weights = self._flat(run)
        return self._constrain(positions), log_weights

    def get_samples(
        self,
        run: int | None = None,
        num_samples: int | None = None,
        rng_key: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Equally weighted posterior samples in constrained space.

        Each run's weighted ensemble is resampled (systematic resampling) to
        ``num_samples`` draws, by default ``num_particles``. ``run=None``
        pools the runs. Repeated draws are exact copies; use
        :meth:`weighted_samples` for estimators that take weights.
        """
        rng_key = jax.random.key(0) if rng_key is None else rng_key
        runs = range(self.num_runs) if run is None else [run]
        pieces = [
            self.resampled_positions(r, num_samples, jax.random.fold_in(rng_key, r))
            for r in runs
        ]
        positions = jax.tree.map(lambda *xs: jnp.concatenate(xs), *pieces)
        return self._constrain(positions)

    def resampled_positions(
        self, run: int, num_samples: int | None = None, rng_key: jax.Array | None = None
    ) -> Any:
        """Equally weighted unconstrained positions of one run, by systematic
        resampling of its weighted ensemble."""
        from blackjax.smc.resampling import systematic

        num_samples = self.num_particles if num_samples is None else num_samples
        rng_key = jax.random.key(0) if rng_key is None else rng_key
        positions, log_weights = self._flat(run)
        idx = systematic(rng_key, jnp.exp(log_weights), num_samples)
        # systematic resampling returns sorted indices; shuffle so the order
        # carries no information about the stored rows
        idx = jax.random.permutation(jax.random.fold_in(rng_key, 1), idx)
        return jax.tree.map(lambda x: x[idx], positions)
