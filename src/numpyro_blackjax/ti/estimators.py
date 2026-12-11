r"""Estimators of :math:`\log(Z_1/Z_0)` from a thermodynamic-integration sweep.

All functions take plain arrays, so they can be checked on synthetic input.
Inputs per direction are laid out ``(num_chains, num_rungs)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

__all__ = [
    "ais_estimate",
    "bar_estimate",
    "groups_error",
    "ti_estimate",
    "trapezoid_weights",
]

BOOTSTRAP_RESAMPLES = 1000
NUM_GROUPS = 10
BAR_BISECTIONS = 200


def trapezoid_weights(betas: jax.Array) -> jax.Array:
    """Weights ``w`` with ``sum(w * f(betas))`` the trapezoid rule on the ladder."""
    gaps = jnp.diff(betas)
    zero = jnp.zeros((1,), betas.dtype)
    return 0.5 * (jnp.concatenate([gaps, zero]) + jnp.concatenate([zero, gaps]))


def ti_estimate(sums_up, sums_down):
    """Mean of the upward and downward per-chain TI means, with its error.

    The error is half the root sum of the two directions' variances of the
    mean over chains (ddof 1). With one chain per direction it is NaN.
    Returns ``(value, error)``.
    """
    value = 0.5 * (jnp.mean(sums_up) + jnp.mean(sums_down))
    if sums_up.shape[0] < 2 or sums_down.shape[0] < 2:
        return value, jnp.full((), jnp.nan, value.dtype)
    up, down = (jnp.std(s, ddof=1) / jnp.sqrt(s.shape[0]) for s in (sums_up, sums_down))
    return value, 0.5 * jnp.sqrt(up**2 + down**2)


def groups_error(betas, delta):
    r"""Each direction's TI error from groups of rungs along one chain.

    The error of Malnati et al. (arXiv 2610.24354, Sec. 5.1-5.2) for one chain
    per direction. Split the rungs into ``min(10, num_rungs)`` runs of
    consecutive rungs of near-equal size (as ``np.array_split``), take
    :math:`\sigma_g`, the standard deviation (ddof 1) of :math:`\Delta` over
    the rungs of run :math:`g`, and return
    :math:`\sqrt{\sum_j w_j^2 \sigma_{g(j)}^2}` with :math:`w_j` the
    trapezoid weights. No detrending and no autocorrelation factor.

    ``delta`` is ``(2, num_rungs)``; returns ``(2,)``.
    """
    n = betas.shape[0]
    groups = np.array_split(np.arange(n), min(NUM_GROUPS, n))
    sd = jnp.concatenate(
        [
            jnp.broadcast_to(
                jnp.std(delta[:, g], axis=1, ddof=1, keepdims=True), (2, g.size)
            )
            for g in groups
        ],
        axis=1,
    )
    w = trapezoid_weights(betas)
    return jnp.sqrt(jnp.sum(w**2 * sd**2, axis=1))


def ais_estimate(log_weights, rng_key, num_resamples: int = BOOTSTRAP_RESAMPLES):
    """Log-mean-exp of the log weights; error by bootstrap over chains.

    With one chain the error is NaN. Returns ``(value, error)``."""
    n = log_weights.shape[0]

    def log_mean_exp(w):
        return logsumexp(w) - jnp.log(n)

    idx = jax.random.randint(rng_key, (num_resamples, n), 0, n)
    boot = jax.vmap(lambda i: log_mean_exp(log_weights[i]))(idx)
    error = jnp.std(boot, ddof=1) if n > 1 else jnp.full((), jnp.nan, boot.dtype)
    return log_mean_exp(log_weights), error


def bar_estimate(forward, reverse):
    r"""Bennett acceptance ratio estimate of :math:`c = \log(Z_1/Z_0)`.

    ``forward`` are log weights of chains run from 0 to 1 (so
    :math:`E[e^{a}] = Z_1/Z_0`) and ``reverse`` those of chains run from 1 to 0
    (:math:`E[e^{b}] = Z_0/Z_1`). :math:`c` solves
    :math:`\sum_i f(M - a_i + c) = \sum_j f(-M - b_j - c)`, with :math:`f` the
    Fermi function and :math:`M = \log(n_F / n_R)`, by bisection. The error is
    the asymptotic standard deviation of Shirts et al. (2003), as computed by
    pymbar's ``"BAR"`` uncertainty method; NaN with one chain in either
    direction. Returns ``(value, error)``.
    """
    n_f, n_r = forward.shape[0], reverse.shape[0]
    shift = jnp.log(n_f / n_r).astype(forward.dtype)

    def fermi(x):
        return jax.nn.sigmoid(-x)

    def imbalance(c):
        return jnp.sum(fermi(shift - forward + c)) - jnp.sum(
            fermi(-shift - reverse - c)
        )

    lo = jnp.minimum(jnp.min(forward), jnp.min(-reverse)) - jnp.abs(shift) - 1.0
    hi = jnp.maximum(jnp.max(forward), jnp.max(-reverse)) + jnp.abs(shift) + 1.0

    def bisect(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        above = imbalance(mid) > 0  # the root is above mid
        return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

    lo, hi = jax.lax.fori_loop(0, BAR_BISECTIONS, bisect, (lo, hi))
    c = 0.5 * (lo + hi)
    f_f = fermi(shift - forward + c)
    f_r = fermi(-shift - reverse - c)
    variance = jnp.var(f_f) / (n_f * jnp.mean(f_f) ** 2) + jnp.var(f_r) / (
        n_r * jnp.mean(f_r) ** 2
    )
    if min(n_f, n_r) < 2:  # the variance needs two draws in each direction
        variance = jnp.full((), jnp.nan, c.dtype)
    return c, jnp.sqrt(variance)
