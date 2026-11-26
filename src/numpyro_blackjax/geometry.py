"""Metric estimators, which compute an inverse mass matrix from a particle population.

A metric estimator is a function ``(positions, grads) -> inverse_mass_matrix``.
``positions`` holds the particles, equally weighted and distributed according
to the current target. ``grads`` holds the gradient of the current target's
log density at each particle. Both have shape ``(num_particles, dim)``. The
result can be anything Blackjax's ``default_metric`` accepts: a ``(dim,)``
diagonal, a ``(dim, dim)`` dense matrix, or a ``LowRankInverseMassMatrix``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.adaptation.metric_estimators import (
    fisher_score_diagonal_from_moments,
    fisher_score_low_rank,
)
from blackjax.mcmc.metrics import LowRankInverseMassMatrix
from jax.flatten_util import ravel_pytree

__all__ = [
    "METRIC_ESTIMATORS",
    "BlockMetric",
    "block",
    "dense",
    "fisher_diag",
    "fisher_low_rank",
    "resolve_metric_estimator",
    "score_diag",
    "variance_diag",
]

MetricEstimator = Callable[[jax.Array, jax.Array], object]

_TINY = 1e-300


def site_slices(position: dict) -> dict[str, slice]:
    """Where each site of one position sits in ``ravel_pytree(position)``.

    Dict pytrees ravel in sorted-key order.
    """
    slices, offset = {}, 0
    for name in sorted(position):
        size = int(np.prod(jnp.shape(position[name]), dtype=int))
        slices[name] = slice(offset, offset + size)
        offset += size
    return slices


def ravel_particles(particles) -> jax.Array:
    """Flatten positions with leaves ``(n, ...)`` to an ``(n, dim)`` array."""
    return jax.vmap(lambda x: ravel_pytree(x)[0])(particles)


def variance_diag(positions: jax.Array, grads: jax.Array) -> jax.Array:
    """Per-coordinate variance of the particles.

    On a multimodal target it measures the distance between modes, not their
    widths.
    """
    del grads
    return jnp.var(positions, axis=0)


def fisher_diag(positions: jax.Array, grads: jax.Array) -> jax.Array:
    r"""Diagonal that minimises the Fisher divergence.

    The diagonal is
    :math:`\sqrt{\operatorname{Var}[x] / \operatorname{Var}[\nabla \log \pi]}`.
    It is Blackjax's ``fisher_score_diagonal`` estimator (Seyboldt et al.),
    computed from population moments. For a Gaussian target with diagonal
    covariance it equals the variance.
    """
    return fisher_score_diagonal_from_moments(
        jnp.var(positions, axis=0), jnp.var(grads, axis=0)
    )


def score_diag(positions: jax.Array, grads: jax.Array) -> jax.Array:
    r"""Inverse score variance, :math:`1 / \operatorname{Var}[\nabla \log \pi]`.

    It uses gradients only. For a Gaussian target with diagonal covariance it
    equals the variance. For a mixture of well-separated modes it tracks the
    widths of the modes rather than their separation.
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


class BlockMetric:
    """Dense on the named sites, a diagonal estimator on the rest.

    Built by :func:`block`. It needs the layout of a position to find its
    sites in ravel order. The mutation therefore calls :meth:`bind` with one
    particle, a dict keyed by site, before estimating. Calling an unbound
    ``BlockMetric`` raises ``TypeError``.
    """

    def __init__(self, sites, diagonal: str | MetricEstimator = "fisher_diag"):
        self.sites = tuple(sites)
        self.diagonal = resolve_metric_estimator(diagonal)

    def bind(self, position: dict) -> MetricEstimator:
        missing = set(self.sites) - set(position)
        if missing:
            raise ValueError(f"block metric: unknown sites {sorted(missing)}")
        index = np.asarray(
            [
                i
                for name, s in site_slices(position).items()
                if name in self.sites
                for i in range(s.start, s.stop)
            ],
            dtype=int,
        )

        def estimator(
            positions: jax.Array, grads: jax.Array
        ) -> LowRankInverseMassMatrix:
            variances = self.diagonal(positions, grads)
            block_ = dense(positions[:, index], grads[:, index])
            block_sd = jnp.sqrt(jnp.diag(block_))
            sigma = jnp.sqrt(variances).at[index].set(block_sd)
            correlation = block_ / jnp.outer(block_sd, block_sd)
            lam, vectors = jnp.linalg.eigh(correlation)
            U = (
                jnp.zeros((positions.shape[1], index.size), positions.dtype)
                .at[index]
                .set(vectors)
            )
            return LowRankInverseMassMatrix(
                sigma=sigma, U=U, lam=jnp.maximum(lam, _TINY)
            )

        return estimator

    def __call__(self, positions, grads):
        raise TypeError("A BlockMetric must be bound to a position layout first.")


def block(sites, diagonal: str | MetricEstimator = "fisher_diag") -> BlockMetric:
    """Dense (shrunk sample covariance) on ``sites``, ``diagonal`` elsewhere.

    Use it for models where a few sites are strongly correlated with each
    other, for example the parameters of one signal, and the rest are close to
    independent. The estimator returns a Blackjax ``LowRankInverseMassMatrix``
    with rank equal to the block size. Its cost is ``O(dim * block size)``,
    so it suits models with thousands of dimensions. Needs float64. Binding
    raises ``ValueError`` if a site in ``sites`` is not in the model.
    """
    return BlockMetric(sites, diagonal)


def bind_metric_estimator(estimator, position: dict) -> MetricEstimator:
    """Bind estimators that need the position layout (see :class:`BlockMetric`)."""
    return estimator.bind(position) if hasattr(estimator, "bind") else estimator


METRIC_ESTIMATORS: dict[str, MetricEstimator] = {
    "variance_diag": variance_diag,
    "fisher_diag": fisher_diag,
    "score_diag": score_diag,
    "dense": dense,
}


def resolve_metric_estimator(metric: str | MetricEstimator) -> MetricEstimator:
    if callable(metric) or hasattr(metric, "bind"):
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
