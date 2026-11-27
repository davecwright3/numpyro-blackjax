r"""Fixed :math:`\beta` ladders for thermodynamic integration.

Every ladder starts at 0, ends at 1 and is strictly increasing. The arrays have
the JAX default float dtype.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

__all__ = [
    "check_ladder",
    "ladder_linear",
    "ladder_power",
    "ladder_sigmoid",
    "neyman_ladder",
]


def _check_count(n: int) -> None:
    if int(n) != n or n < 2:
        raise ValueError(f"A ladder needs an integer number of rungs >= 2; got {n!r}.")


def _unit(n: int) -> np.ndarray:
    _check_count(n)
    return np.linspace(0.0, 1.0, int(n))


def ladder_linear(n: int) -> jnp.ndarray:
    """``n`` evenly spaced rungs from 0 to 1."""
    return jnp.asarray(_unit(n))


def ladder_power(n: int, alpha: float) -> jnp.ndarray:
    r"""Rungs at evenly spaced quantiles of Beta(``alpha``, 1) (Xie et al. 2011).

    :math:`\beta_k = (k / (n - 1))^{1/\alpha}`. With ``alpha < 1`` the rungs
    crowd near 0, where the integrand of prior-to-posterior TI is steepest;
    Xie et al. found 0.2 to 0.4 best.
    """
    if not alpha > 0:
        raise ValueError(f"alpha must be positive; got {alpha!r}.")
    return jnp.asarray(_unit(n) ** (1.0 / alpha))


def ladder_sigmoid(n: int, steepness: float = 4.0) -> jnp.ndarray:
    r"""Rungs crowded at both ends, for model-switch paths.

    This package's own sigmoid schedule, at evenly spaced :math:`u`:
    :math:`\beta(u) = \tfrac12 + \tfrac12 \tanh(s (u - \tfrac12)) / \tanh(s/2)`,
    with :math:`s` = ``steepness``. The gap between rungs at the ends is
    :math:`\cosh^2(s/2)` times smaller than in the middle (14 for the default).
    Larger ``steepness`` crowds the ends more. Malnati et al. (Sec. 3.1)
    attribute the idea of a sigmoidal ladder for model-switch paths to Lepage
    et al. (2007); this formula is not taken from that paper.
    """
    if not steepness > 0:
        raise ValueError(f"steepness must be positive; got {steepness!r}.")
    u = _unit(n)
    beta = 0.5 + 0.5 * np.tanh(steepness * (u - 0.5)) / np.tanh(steepness / 2)
    beta[0], beta[-1] = 0.0, 1.0
    return jnp.asarray(beta)


def check_ladder(ladder) -> jnp.ndarray:
    """Return ``ladder`` as an array, or build a linear one from a rung count.

    Raises ``ValueError`` unless the result is 1-D, strictly increasing, and
    runs from exactly 0 to exactly 1.
    """
    if np.ndim(ladder) == 0:
        return ladder_linear(ladder)
    betas = np.asarray(ladder, dtype=float)
    if betas.ndim != 1 or betas.size < 2:
        raise ValueError(
            f"The ladder must be a 1-D array of >= 2 rungs; got {ladder!r}."
        )
    if betas[0] != 0.0 or betas[-1] != 1.0:
        raise ValueError(
            f"The ladder must start at 0 and end at 1; got {betas[0]} and {betas[-1]}."
        )
    if not np.all(np.diff(betas) > 0):
        raise ValueError("The ladder must be strictly increasing.")
    return jnp.asarray(betas)


NEYMAN_METHODS = ("groups", "smoothed")
FLOOR_ITERATIONS = 200
# "smoothed" estimates the spread at a rung across chains, so it needs this many
# chains in total.
MIN_CHAINS_SMOOTHED = 4


def _pooled_sd(mean, var, axis):
    """Spread of all Delta values behind per-(direction, rung) moments.

    ``mean`` and ``var`` (ddof 0) are over each direction's chains; every cell
    holds the same number of chains, so pooling is a plain average of the
    first two moments over ``axis``.
    """
    second = np.mean(var + mean**2, axis=axis)
    first = np.mean(mean, axis=axis)
    return np.sqrt(np.maximum(second - first**2, 0.0))


def _place(edges, sigma, num_rungs, floor):
    """Rungs at the quantiles of a density piecewise constant on ``edges``.

    The density is max(sigma, c) with c = floor * mean density, a fixed point
    found by iteration (a contraction, since floor < 1). Every interval then has
    at least ``floor`` times the mean density.
    """
    widths = np.diff(edges)
    if not np.sum(widths * sigma) > 0:
        sigma = np.ones_like(sigma)
    c = 0.0
    for _ in range(FLOOR_ITERATIONS):
        c = floor * np.sum(widths * np.maximum(sigma, c))
    density = np.maximum(sigma, c)
    cdf = np.concatenate([[0.0], np.cumsum(widths * density)])
    cdf /= cdf[-1]
    ladder = np.interp(np.linspace(0.0, 1.0, num_rungs), cdf, edges)
    ladder[0], ladder[-1] = 0.0, 1.0
    return ladder


def neyman_ladder(
    result,
    num_rungs: int,
    *,
    method: str = "groups",
    num_groups: int = 10,
    window: int | None = None,
    floor: float = 0.1,
) -> jnp.ndarray:
    r"""A ladder whose rung density follows the spread of :math:`\Delta`.

    Neyman allocation (Malnati et al. Sec. 3.2 to 3.4): the variance of the
    TI estimate is smallest when the density of rungs in :math:`\beta` is
    proportional to the standard deviation :math:`\sigma(\beta)` of
    :math:`\Delta`. A pure function of a previous
    :class:`~numpyro_blackjax.results.TIResult` (its ``betas``, ``delta_mean``
    and ``delta_var``); nothing is sampled.

    Parameters
    ----------
    result
        A previous run.
    num_rungs
        Rungs of the new ladder, which starts at 0, ends at 1 and is strictly
        increasing.
    method
        - ``"groups"`` (default, the paper's Sec. 3.4): split the old rungs
          into ``num_groups`` runs of consecutive rungs with equal numbers of
          rungs. :math:`\sigma` of a run is the spread of all its
          :math:`\Delta` values, pooling rungs, chains and both directions,
          so it includes the change of the mean across the run, as in the
          paper. The density is constant over each run's range of
          :math:`\beta`, from its first rung to the next run's first rung.
          Works with any number of chains, one per direction included.
        - ``"smoothed"`` (experimental; not in the paper): :math:`\sigma` at
          each rung is the spread of :math:`\Delta` over the chains of both
          directions, smoothed by a moving average of ``window`` rungs (default
          ``len(betas) // 100``, at least 1). It follows :math:`\sigma(\beta)`
          more closely than 10 groups, but it estimates the spread across
          chains rather than along the ladder, so it needs at least 4 chains in
          total; with fewer it raises ``ValueError``.
    num_groups
        Runs of rungs for ``"groups"``.
    window
        Moving-average width in rungs for ``"smoothed"``.
    floor
        In ``(0, 1)``. Every part of the ladder keeps at least ``floor`` times
        the mean rung density, so a region where :math:`\Delta` happened not to
        vary is still sampled. The density is :math:`\max(\sigma, c)` with
        :math:`c` = ``floor`` times the mean of that density.

    Raises
    ------
    ValueError
        For a ``method`` other than the two above, a ``num_rungs`` below 2, a
        ``floor`` outside ``(0, 1)``, ``num_groups`` outside 1 to the old
        number of rungs, or ``"smoothed"`` with fewer than 4 chains.
    """
    _check_count(num_rungs)
    if method not in NEYMAN_METHODS:
        raise ValueError(f"method must be one of {NEYMAN_METHODS}; got {method!r}.")
    if not 0.0 < floor < 1.0:
        raise ValueError(f"floor must be in (0, 1); got {floor!r}.")
    betas = np.asarray(result.betas, dtype=float)
    mean = np.asarray(result.delta_mean, dtype=float)
    var = np.asarray(result.delta_var, dtype=float)
    n = betas.size
    if method == "groups":
        if not 1 <= num_groups <= n:
            raise ValueError(
                f"num_groups must be between 1 and the number of rungs ({n}); got "
                f"{num_groups!r}."
            )
        groups = np.array_split(np.arange(n), num_groups)
        edges = np.array([betas[g[0]] for g in groups] + [1.0])
        sigma = np.array([_pooled_sd(mean[:, g], var[:, g], axis=None) for g in groups])
    else:
        num_chains = 2 * np.shape(result.ti_sums)[1]
        if num_chains < MIN_CHAINS_SMOOTHED:
            raise ValueError(
                f'method="smoothed" estimates the spread across chains and needs at '
                f"least {MIN_CHAINS_SMOOTHED} chains in total; this run had "
                f'{num_chains}. Use method="groups".'
            )
        width = max(1, n // 100) if window is None else int(window)
        per_rung = _pooled_sd(mean, var, axis=0)
        kernel = np.ones(width)
        sigma = np.convolve(per_rung, kernel, "same") / np.convolve(
            np.ones(n), kernel, "same"
        )
        edges = np.concatenate([[0.0], 0.5 * (betas[1:] + betas[:-1]), [1.0]])
    return jnp.asarray(_place(edges, sigma, int(num_rungs), floor))
