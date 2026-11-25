"""Gaussian mixtures fitted to a particle population by EM.

The independence Metropolis-Hastings move of
:func:`~numpyro_blackjax_samplers.kernels.gmm_move` uses them as its proposal.
Every function runs inside ``jit``, and EM runs a fixed number of iterations.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ["GMM", "fit_gmm", "gmm_logpdf", "gmm_sample", "make_gmm", "scale_gmm"]

_TINY = 1e-300


class GMM(NamedTuple):
    log_weights: jax.Array  # (K,)
    means: jax.Array  # (K, m)
    cholesky: jax.Array  # (K, m, m) lower-triangular factors of the covariances
    inverse_cholesky: jax.Array  # (K, m, m) their inverses


def make_gmm(log_weights, means, cholesky) -> GMM:
    eye = jnp.eye(means.shape[-1], dtype=means.dtype)
    inverse = jax.vmap(lambda L: jax.scipy.linalg.solve_triangular(L, eye, lower=True))(
        cholesky
    )
    return GMM(log_weights, means, cholesky, inverse)


def _component_logpdf(x, gmm: GMM):
    """Log density of each component at points ``x`` of shape ``(n, m)``.

    Returns shape ``(n, K)``.
    """
    m = x.shape[-1]
    diff = x[:, None, :] - gmm.means[None]  # (n, K, m)
    z = jnp.einsum("kij,nkj->nki", gmm.inverse_cholesky, diff)
    log_det = jnp.sum(
        jnp.log(jnp.abs(jnp.diagonal(gmm.cholesky, axis1=-2, axis2=-1))), -1
    )
    return -0.5 * jnp.sum(z**2, -1) - log_det - 0.5 * m * jnp.log(2 * jnp.pi)


def scale_gmm(gmm: GMM, scale: float) -> GMM:
    """Multiply every component's standard deviations by ``scale``."""
    return gmm._replace(
        cholesky=gmm.cholesky * scale, inverse_cholesky=gmm.inverse_cholesky / scale
    )


def gmm_logpdf(gmm: GMM, x: jax.Array) -> jax.Array:
    """Log density at a single point ``x`` of shape ``(m,)``."""
    return logsumexp(gmm.log_weights + _component_logpdf(x[None], gmm)[0])


def gmm_sample(rng_key: jax.Array, gmm: GMM) -> jax.Array:
    """One draw, shape ``(m,)``."""
    k_key, z_key = jax.random.split(rng_key)
    k = jax.random.categorical(k_key, gmm.log_weights)
    z = jax.random.normal(z_key, gmm.means.shape[1:], gmm.means.dtype)
    return gmm.means[k] + gmm.cholesky[k] @ z


def _kmeans_plus_plus(rng_key, x, num_components):
    n = x.shape[0]
    first_key, rest_key = jax.random.split(rng_key)
    centres = jnp.zeros((num_components, x.shape[1]), x.dtype)
    centres = centres.at[0].set(x[jax.random.randint(first_key, (), 0, n)])
    d2 = jnp.sum((x - centres[0]) ** 2, -1)

    def body(carry, inp):
        centres, d2 = carry
        key, k = inp
        idx = jax.random.categorical(key, jnp.log(jnp.maximum(d2, _TINY)))
        centres = centres.at[k].set(x[idx])
        d2 = jnp.minimum(d2, jnp.sum((x - x[idx]) ** 2, -1))
        return (centres, d2), None

    (centres, _), _ = jax.lax.scan(
        body,
        (centres, d2),
        (jax.random.split(rest_key, num_components - 1), jnp.arange(1, num_components)),
    )
    return centres


def fit_gmm(
    rng_key: jax.Array,
    x: jax.Array,
    num_components: int,
    *,
    num_iterations: int = 50,
    covariance: str = "full",
    regularization: float = 1e-6,
) -> GMM:
    """Maximum-likelihood mixture of ``num_components`` Gaussians by EM.

    EM starts from a k-means++ initialisation. Each covariance gets
    ``regularization`` times the population variance added to its diagonal. A
    component whose total responsibility falls below one particle is reset to
    the population mean and covariance.

    Parameters
    ----------
    rng_key
        Key for the k-means++ initialisation.
    x
        Equally weighted points, shape ``(n, m)``.
    num_components
        Number of mixture components ``K``.
    num_iterations
        EM iterations, a fixed number.
    covariance
        ``"full"`` or ``"diag"``. Any other value raises ``ValueError``.
    regularization
        Fraction of the population variance added to each covariance diagonal.

    Returns
    -------
    GMM
    """
    if covariance not in ("full", "diag"):
        raise ValueError("covariance must be 'full' or 'diag'.")
    dtype = x.dtype
    pop_mean = jnp.mean(x, 0)
    pop_var = jnp.maximum(jnp.var(x, 0), _TINY)
    pop_cov = (
        jnp.atleast_2d(jnp.cov(x, rowvar=False))
        if covariance == "full"
        else jnp.diag(pop_var)
    )
    jitter = jnp.diag(regularization * pop_var + _TINY)

    def m_step(resp):
        nk = jnp.sum(resp, 0)  # (K,)
        safe = jnp.maximum(nk, _TINY)
        means = (resp.T @ x) / safe[:, None]
        diff = x[None] - means[:, None]  # (K, n, m)
        if covariance == "full":
            cov = jnp.einsum("nk,kni,knj->kij", resp, diff, diff) / safe[:, None, None]
        else:
            cov = jax.vmap(jnp.diag)(
                jnp.einsum("nk,kni->ki", resp, diff**2) / safe[:, None]
            )
        empty = nk < 1.0
        means = jnp.where(empty[:, None], pop_mean, means)
        cov = jnp.where(empty[:, None, None], pop_cov, cov) + jitter
        log_weights = jnp.log(jnp.maximum(nk, 1.0) / jnp.sum(jnp.maximum(nk, 1.0)))
        return make_gmm(log_weights, means, jnp.linalg.cholesky(cov))

    def e_step(gmm):
        log_r = gmm.log_weights + _component_logpdf(x, gmm)
        return jnp.exp(log_r - logsumexp(log_r, -1, keepdims=True))

    # start: hard assignment to k-means++ centres
    centres = _kmeans_plus_plus(rng_key, x, num_components)
    labels = jnp.argmin(jnp.sum((x[:, None] - centres[None]) ** 2, -1), -1)
    gmm = m_step(jax.nn.one_hot(labels, num_components, dtype=dtype))
    gmm = jax.lax.fori_loop(0, num_iterations, lambda _, g: m_step(e_step(g)), gmm)
    return gmm
