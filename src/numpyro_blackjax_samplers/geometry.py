"""Metric estimators: particle populations -> inverse mass matrices.

A metric estimator is a function ``(positions, grads) -> inverse_mass_matrix``
where ``positions`` and ``grads`` have shape ``(num_particles, dim)``: the
particles, equally weighted and distributed according to the current target,
and the gradient of the current target's log density at each of them. The
result is anything Blackjax's ``default_metric`` accepts: a ``(dim,)`` diagonal,
a ``(dim, dim)`` dense matrix, or a ``LowRankInverseMassMatrix``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from blackjax.adaptation.metric_estimators import (
    fisher_score_diagonal_from_moments,
    fisher_score_low_rank,
)

__all__ = [
    "METRIC_ESTIMATORS",
    "dense",
    "fisher_diag",
    "fisher_low_rank",
    "resolve_metric_estimator",
    "score_diag",
    "variance_diag",
]

MetricEstimator = Callable[[jax.Array, jax.Array], object]

_TINY = 1e-300


def variance_diag(positions: jax.Array, grads: jax.Array) -> jax.Array:
    """Per-coordinate variance of the particles.

    The textbook choice. On a multimodal target it is dominated by the distance
    between modes, not their widths.
    """
    del grads
    return jnp.var(positions, axis=0)


def fisher_diag(positions: jax.Array, grads: jax.Array) -> jax.Array:
    r"""Fisher-divergence-minimising diagonal,
    :math:`\sqrt{\operatorname{Var}[x] / \operatorname{Var}[\nabla \log \pi]}`.

    Blackjax's ``fisher_score_diagonal`` estimator (Seyboldt et al.), evaluated
    from population moments. Equal to the variance for a Gaussian target.
    """
    return fisher_score_diagonal_from_moments(
        jnp.var(positions, axis=0), jnp.var(grads, axis=0)
    )


def score_diag(positions: jax.Array, grads: jax.Array) -> jax.Array:
    r"""Inverse score variance, :math:`1 / \operatorname{Var}[\nabla \log \pi]`.

    Uses gradients only. For a Gaussian target it equals the variance; for a
    mixture of well-separated modes it tracks the widths of the modes rather
    than their separation.
    """
    del positions
    return 1.0 / jnp.maximum(jnp.var(grads, axis=0), _TINY)


def dense(positions: jax.Array, grads: jax.Array) -> jax.Array:
    """Sample covariance, shrunk towards its diagonal.

    The shrinkage weight ``dim / (num_particles + dim)`` vanishes when there are
    many more particles than dimensions and keeps the estimate positive
    definite when there are not.
    """
    del grads
    num_particles, dim = positions.shape
    cov = jnp.atleast_2d(jnp.cov(positions, rowvar=False))
    shrink = dim / (num_particles + dim)
    return (1.0 - shrink) * cov + shrink * jnp.diag(jnp.diag(cov))


def fisher_low_rank(max_rank: int, **kwargs) -> MetricEstimator:
    """Diagonal plus rank-``max_rank`` metric (Blackjax ``fisher_score_low_rank``).

    Returns a ``LowRankInverseMassMatrix``. Requires float64.
    """

    def estimator(positions: jax.Array, grads: jax.Array):
        return fisher_score_low_rank(positions, grads, max_rank, **kwargs)

    return estimator


METRIC_ESTIMATORS: dict[str, MetricEstimator] = {
    "variance_diag": variance_diag,
    "fisher_diag": fisher_diag,
    "score_diag": score_diag,
    "dense": dense,
}


def resolve_metric_estimator(metric: str | MetricEstimator) -> MetricEstimator:
    if callable(metric):
        return metric
    try:
        return METRIC_ESTIMATORS[metric]
    except KeyError:
        raise ValueError(
            f"Unknown metric {metric!r}; choose one of {sorted(METRIC_ESTIMATORS)} "
            "or pass a callable (positions, grads) -> inverse_mass_matrix."
        ) from None


def all_finite(tree) -> jax.Array:
    """True if every leaf of ``tree`` is finite everywhere."""
    leaves = jax.tree.leaves(tree)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in leaves]))
