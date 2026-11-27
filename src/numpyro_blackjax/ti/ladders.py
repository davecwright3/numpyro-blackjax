r"""Fixed :math:`\beta` ladders for thermodynamic integration.

Every ladder starts at 0, ends at 1 and is strictly increasing. The arrays have
the JAX default float dtype.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

__all__ = ["check_ladder", "ladder_linear", "ladder_power", "ladder_sigmoid"]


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
