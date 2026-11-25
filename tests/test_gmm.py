"""Gaussian-mixture fitting used by the global move."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from numpyro_blackjax_samplers.gmm import fit_gmm, gmm_logpdf, gmm_sample, scale_gmm


def two_blobs(n=3000, weight=0.7):
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    which = jax.random.uniform(k1, (n,)) < weight
    a = jnp.array([3.0, 0.0, 1.0]) + 0.3 * jax.random.normal(k2, (n, 3))
    cov = jnp.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 0.5]])
    b = (
        jnp.array([-3.0, 1.0, 0.0])
        + jax.random.normal(k3, (n, 3)) @ jnp.linalg.cholesky(cov).T
    )
    return jnp.where(which[:, None], a, b), weight, cov


@pytest.mark.parametrize("covariance", ["full", "diag"])
def test_fit_recovers_well_separated_components(covariance):
    x, weight, cov = two_blobs()
    gmm = fit_gmm(jax.random.key(1), x, 2, covariance=covariance)
    k = int(jnp.argmax(gmm.means[:, 0]))
    np.testing.assert_allclose(jnp.exp(gmm.log_weights[k]), weight, atol=0.03)
    np.testing.assert_allclose(gmm.means[k], [3.0, 0.0, 1.0], atol=0.05)
    np.testing.assert_allclose(gmm.means[1 - k], [-3.0, 1.0, 0.0], atol=0.1)
    fitted = gmm.cholesky[1 - k] @ gmm.cholesky[1 - k].T
    expected = cov if covariance == "full" else jnp.diag(jnp.diag(cov))
    np.testing.assert_allclose(fitted, expected, atol=0.1)


def test_extra_components_are_harmless():
    x, _, _ = two_blobs()
    gmm = fit_gmm(jax.random.key(2), x, 6)
    assert bool(jnp.all(jnp.isfinite(gmm.cholesky)))
    np.testing.assert_allclose(jnp.sum(jnp.exp(gmm.log_weights)), 1.0, rtol=1e-12)


def test_logpdf_is_normalised_and_matches_samples():
    x, _, _ = two_blobs(n=500)
    gmm = scale_gmm(fit_gmm(jax.random.key(3), x[:, :2], 2), 1.3)
    draws = jax.vmap(lambda k: gmm_sample(k, gmm))(
        jax.random.split(jax.random.key(4), 20000)
    )
    # importance check: E_q[1] = 1 under a broad Gaussian reference
    ref_sd = 6.0
    y = ref_sd * jax.random.normal(jax.random.key(5), (200000, 2))
    log_ref = jnp.sum(jax.scipy.stats.norm.logpdf(y, 0.0, ref_sd), -1)
    log_q = jax.vmap(lambda v: gmm_logpdf(gmm, v))(y)
    integral = jnp.exp(logsumexp(log_q - log_ref) - jnp.log(y.shape[0]))
    np.testing.assert_allclose(integral, 1.0, atol=0.02)
    # sampler and density agree on the component weights
    k = int(jnp.argmax(gmm.means[:, 0]))
    np.testing.assert_allclose(
        jnp.mean(draws[:, 0] > 0.0), jnp.exp(gmm.log_weights[k]), atol=0.015
    )
