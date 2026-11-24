"""Result containers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

__all__ = ["EnsembleResult", "MCMCResult", "PersistentSMCResult", "TemperedSMCResult"]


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
        ``(num_runs, num_rows_max, num_particles)``. Unused rows have ``-inf``.
    num_rows
        Rows filled in each run. These are the initial batches plus one row per
        step. A run from the prior starts with ``floor(target_ess) + 1`` batches
        of prior draws, a run from ``init`` with one.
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
        pools the runs. Repeated draws are exact copies. Use
        :meth:`weighted_samples` for estimators that accept weights.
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
        """Equally weighted unconstrained positions of one run.

        They come from systematic resampling of the run's weighted ensemble.
        """
        from blackjax.smc.resampling import systematic

        num_samples = self.num_particles if num_samples is None else num_samples
        rng_key = jax.random.key(0) if rng_key is None else rng_key
        positions, log_weights = self._flat(run)
        idx = systematic(rng_key, jnp.exp(log_weights), num_samples)
        # Systematic resampling returns sorted indices. Shuffle them so the
        # order of the draws does not depend on the stored rows.
        idx = jax.random.permutation(jax.random.fold_in(rng_key, 1), idx)
        return jax.tree.map(lambda x: x[idx], positions)


@dataclasses.dataclass(frozen=True)
class MCMCResult:
    """Output of an ensemble MCMC sampler (:class:`~numpyro_blackjax_samplers.ChEES`,
    :class:`~numpyro_blackjax_samplers.MEADS`).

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
        Leapfrog steps (gradient evaluations) spent on each draw.
    parameters
        The tuned kernel parameters returned by the warmup (step size,
        trajectory length or damping, metric).
    warmup_acceptance_rate
        Mean acceptance probability over chains at each warmup step.
    warmup_step_size
        Step size at each warmup step (MEADS: mean over folds).
    num_warmup_gradients
        Gradient evaluations per chain during warmup.
    superchain_size
        Chains per superchain when the sampler ran with ``superchains``, else
        None; see :attr:`superchain_ids`.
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

    def summary(self, sites=None, prob: float = 0.9) -> dict:
        """``numpyro.diagnostics.summary`` of the constrained draws (mean, sd,
        quantiles, split-chain effective sample size ``n_eff`` and
        ``r_hat``), optionally restricted to ``sites``."""
        from numpyro.diagnostics import summary

        samples = self.get_samples(group_by_chain=True)
        if sites is not None:
            samples = {k: samples[k] for k in sites}
        return summary(samples, prob=prob, group_by_chain=True)

    def print_summary(self, sites=None, prob: float = 0.9) -> None:
        """Print the summary table, as ``numpyro.infer.MCMC.print_summary``."""
        from numpyro.diagnostics import print_summary

        samples = self.get_samples(group_by_chain=True)
        if sites is not None:
            samples = {k: samples[k] for k in sites}
        print_summary(samples, prob=prob, group_by_chain=True)
        print(f"Number of divergences: {int(self.num_divergent)}")


@dataclasses.dataclass(frozen=True)
class EnsembleResult:
    """Output of an ensemble sampler that returns each chain's final state.

    :class:`~numpyro_blackjax_samplers.LAPS` returns this result.

    Attributes
    ----------
    positions
        One draw per chain in unconstrained space, keyed by site, with leaves
        of shape ``(num_chains, ...)``.
    parameters
        Tuned values at the end of the run (step size, steps per sample,
        trajectory length).
    num_gradients
        Gradient evaluations per chain.
    diagnostics
        The sampler's own per-step histories, as NumPy arrays keyed by phase
        and name (for LAPS: Blackjax's ``phase_1`` / ``phase_2`` info, e.g.
        ``equi_diag``, ``R_max``, ``step_size``, ``acc_prob``).
    """

    positions: Any
    parameters: dict
    num_gradients: int
    diagnostics: dict
    _constrain: Callable = dataclasses.field(repr=False)

    @property
    def num_chains(self) -> int:
        return jax.tree.leaves(self.positions)[0].shape[0]

    def get_samples(self) -> dict[str, jax.Array]:
        """Draws in constrained space, including deterministic sites.

        Leaves have leading axis ``num_chains``. The dict can be passed to
        ``Predictive``.
        """
        return self._constrain(self.positions)

    def summary(self, sites=None, prob: float = 0.9) -> dict:
        """Mean, standard deviation, median and central ``prob`` interval per site.

        There is one draw per chain, so the summary has no r_hat or n_eff.
        Judge convergence from ``diagnostics`` and from agreement between runs.
        """
        samples = self.get_samples()
        if sites is not None:
            samples = {k: samples[k] for k in sites}
        low, high = (1 - prob) / 2, (1 + prob) / 2
        return {
            k: {
                "mean": jnp.mean(v, 0),
                "std": jnp.std(v, 0),
                "median": jnp.median(v, 0),
                f"{100 * low:.1f}%": jnp.quantile(v, low, axis=0),
                f"{100 * high:.1f}%": jnp.quantile(v, high, axis=0),
            }
            for k, v in samples.items()
        }
