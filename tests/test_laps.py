"""LAPS: accuracy on known posteriors, result API, and use as an SMC init."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import Predictive
from test_mcmc import Y, gaussian, gaussian_posterior

from numpyro_blackjax_samplers import LAPS, EnsembleResult, TemperedSMC

NUM_CHAINS = 512


def gamma_poisson_2d(y):
    # two independent copies: LAPS needs at least two dimensions
    lam = numpyro.sample("lam", dist.Gamma(2.0, 1.0).expand([2]).to_event(1))
    numpyro.sample("y", dist.Poisson(lam[:, None]).to_event(2), obs=jnp.broadcast_to(y, (2,) + y.shape))


def test_correlated_gaussian():
    result = LAPS(gaussian, num_chains=NUM_CHAINS, num_burn_in=800, num_gradients=1000).run(
        jax.random.key(0)
    )
    mean, cov = gaussian_posterior()
    sd = jnp.sqrt(jnp.diag(cov))
    x = result.get_samples()["x"]
    # one draw per chain; if converged they are close to independent
    np.testing.assert_array_less(np.abs((x.mean(0) - mean) / sd), 5 / np.sqrt(NUM_CHAINS))
    np.testing.assert_allclose(np.asarray(x.std(0)), np.asarray(sd), rtol=0.1)
    np.testing.assert_allclose(np.corrcoef(np.asarray(x[:, 0]), np.asarray(x[:, 1]))[0, 1], 0.9, atol=0.04)


def test_constrained_conjugate():
    result = LAPS(gamma_poisson_2d, num_chains=NUM_CHAINS, num_burn_in=500, num_gradients=1000).run(
        jax.random.key(1), Y
    )
    shape, rate = 2.0 + Y.sum(), 1.0 + len(Y)
    lam = result.get_samples()["lam"]
    sd = jnp.sqrt(shape) / rate
    np.testing.assert_array_less(np.abs((lam.mean(0) - shape / rate) / sd), 5 / np.sqrt(NUM_CHAINS))
    np.testing.assert_allclose(np.asarray(lam.std(0)), float(sd), rtol=0.12)


def test_result_api_and_smc_init():
    result = LAPS(gaussian, num_chains=64, num_burn_in=200, num_gradients=300).run(jax.random.key(2))
    assert isinstance(result, EnsembleResult) and result.num_chains == 64
    samples = result.get_samples()
    assert samples["x"].shape == (64, 5)
    np.testing.assert_allclose(samples["x_sum"], samples["x"].sum(-1), rtol=1e-12)
    assert {"step_size", "steps_per_sample", "burn_in_steps"} <= set(result.parameters)
    assert result.num_gradients > result.parameters["burn_in_steps"]
    assert "equi_diag" in result.diagnostics["phase_1"]
    assert set(result.summary()["x"]) >= {"mean", "std", "median"}
    assert Predictive(gaussian, posterior_samples=samples, return_sites=["x_sum"])(
        jax.random.key(3)
    )["x_sum"].shape == (64,)

    def reference(y):
        lam = numpyro.sample("lam", dist.Gamma(2.0, 1.0).expand([2]).to_event(1))
        numpyro.sample("y", dist.Poisson(lam[:, None]).to_event(2), obs=jnp.broadcast_to(y[:5], (2, 5)))

    first = LAPS(reference, num_chains=256, num_burn_in=500, num_gradients=1000).run(jax.random.key(4), Y)
    path = TemperedSMC(
        gamma_poisson_2d, reference=reference, init=first, num_particles=512, num_independent_runs=2
    ).run(jax.random.key(5), Y)

    def log_evidence(y):
        a, b = 2.0, 1.0
        post_a, post_b = a + y.sum(), b + len(y)
        return (
            a * jnp.log(b) - jax.scipy.special.gammaln(a)
            + jax.scipy.special.gammaln(post_a) - post_a * jnp.log(post_b)
            - jnp.sum(jax.scipy.special.gammaln(y + 1.0))
        )

    expected = 2 * (log_evidence(Y) - log_evidence(Y[:5]))
    np.testing.assert_allclose(np.asarray(path.log_Z), float(expected), atol=0.08)


def test_unconverged_run_warns():
    def badly_scaled():
        numpyro.sample("x", dist.Normal(0.0, jnp.array([1e-3, 1.0, 1e3])).to_event(1))

    with pytest.warns(UserWarning, match="acceptance"):
        LAPS(badly_scaled, num_chains=64, num_burn_in=20, num_gradients=200).run(jax.random.key(6))


def test_one_dimension_refused():
    def one_d(y):
        lam = numpyro.sample("lam", dist.Gamma(2.0, 1.0))
        numpyro.sample("y", dist.Poisson(lam), obs=y)

    with pytest.raises(ValueError, match="at least 2"):
        LAPS(one_d, num_chains=8).run(jax.random.key(0), Y)
