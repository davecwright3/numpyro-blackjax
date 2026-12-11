"""TemperedSMC on NumPyro models with constraints, deterministic sites, factors."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import MCMC, NUTS, Predictive
from scipy import stats

from numpyro_blackjax import TemperedSMC

Y = jnp.array([0.3, -1.2, 2.1, 0.8, 1.5, 0.1, -0.4, 1.9])
TRIALS = jnp.array([10, 12, 8])
SUCCESSES = jnp.array([3, 7, 2])


def constrained_model(y, trials, successes=None):
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    p = numpyro.sample("p", dist.Beta(1.0, 1.0))
    numpyro.deterministic("snr", mu / sigma)
    with numpyro.plate("data", y.shape[0]):
        numpyro.sample("y", dist.Normal(mu, sigma), obs=y)
    with numpyro.plate("groups", trials.shape[0]):
        numpyro.sample("successes", dist.Binomial(trials, p), obs=successes)


@pytest.mark.slow
def test_constrained_model_matches_nuts_and_feeds_predictive():
    result = TemperedSMC(
        constrained_model, num_particles=2000, num_independent_runs=4
    ).run(jax.random.key(0), Y, TRIALS, successes=SUCCESSES)
    samples = result.get_samples()

    assert set(samples) == {"sigma", "mu", "p", "snr"}
    assert jnp.all(samples["sigma"] > 0.0)
    assert jnp.all((samples["p"] > 0.0) & (samples["p"] < 1.0))
    np.testing.assert_allclose(samples["snr"], samples["mu"] / samples["sigma"])

    # p has a conjugate Beta posterior
    posterior_p = stats.beta(
        1 + int(SUCCESSES.sum()), 1 + int((TRIALS - SUCCESSES).sum())
    )
    np.testing.assert_allclose(samples["p"].mean(), posterior_p.mean(), atol=0.01)
    np.testing.assert_allclose(samples["p"].std(), posterior_p.std(), rtol=0.05)

    mcmc = MCMC(
        NUTS(constrained_model), num_warmup=500, num_samples=4000, progress_bar=False
    )
    mcmc.run(jax.random.key(1), Y, TRIALS, successes=SUCCESSES)
    reference = mcmc.get_samples()
    for name in ("mu", "sigma"):
        np.testing.assert_allclose(
            samples[name].mean(), reference[name].mean(), atol=0.06
        )
        np.testing.assert_allclose(samples[name].std(), reference[name].std(), rtol=0.1)

    predictive = Predictive(constrained_model, posterior_samples=samples)
    draws = predictive(jax.random.key(2), Y, TRIALS)
    assert draws["successes"].shape == (8000, 3)


def test_factor_likelihood_with_hard_boundary():
    """A likelihood that is -inf on half of the prior: no NaNs, right answer."""

    def model():
        x = numpyro.sample("x", dist.Normal(0.0, 1.0))
        numpyro.factor("loglike", jnp.where(x > 0.0, 0.0, -jnp.inf))

    result = TemperedSMC(model, num_particles=2000, num_independent_runs=8).run(
        jax.random.key(3)
    )
    x = result.get_samples()["x"]
    assert jnp.all(jnp.isfinite(x)) and jnp.all(x > 0.0)
    # posterior is a half-normal; evidence is P(x > 0) = 1/2
    np.testing.assert_allclose(x.mean(), np.sqrt(2 / np.pi), atol=0.02)
    np.testing.assert_allclose(result.log_Z, np.log(0.5), atol=0.05)


def test_model_without_likelihood_returns_the_prior():
    def model():
        numpyro.sample("x", dist.Uniform(-1.0, 3.0))

    result = TemperedSMC(model, num_particles=2000).run(jax.random.key(4))
    assert int(result.num_steps[0]) == 1
    np.testing.assert_allclose(result.log_Z, 0.0, atol=1e-12)
    x = np.asarray(result.get_samples()["x"])
    assert stats.kstest(x, stats.uniform(-1.0, 4.0).cdf).pvalue > 1e-3
