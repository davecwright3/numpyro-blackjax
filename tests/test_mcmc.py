"""Ensemble MCMC samplers: accuracy on targets with known posteriors, and API."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import Predictive

from numpyro_blackjax_samplers import AdjustedMCLMC, ChEES, MCMCResult, TemperedSMC

SCALES = jnp.array([0.05, 0.3, 1.0, 3.0, 10.0])
CORR = 0.9


def gaussian_covariance():
    corr = (
        jnp.eye(5)
        .at[0, 1]
        .set(CORR)
        .at[1, 0]
        .set(CORR)
        .at[3, 4]
        .set(-CORR)
        .at[4, 3]
        .set(-CORR)
    )
    return corr * jnp.outer(SCALES, SCALES)


def gaussian():
    # a correlated, badly scaled Gaussian written as a "likelihood" on a flat-ish prior
    x = numpyro.sample("x", dist.Normal(0.0, 100.0).expand([5]).to_event(1))
    cov = gaussian_covariance()
    numpyro.factor("target", dist.MultivariateNormal(jnp.zeros(5), cov).log_prob(x))
    numpyro.deterministic("x_sum", jnp.sum(x))


def gaussian_posterior():
    prior_precision = jnp.eye(5) / 100.0**2
    cov = jnp.linalg.inv(jnp.linalg.inv(gaussian_covariance()) + prior_precision)
    return jnp.zeros(5), cov


def gamma_poisson(y):
    lam = numpyro.sample("lam", dist.Gamma(2.0, 1.0))
    numpyro.sample("y", dist.Poisson(lam), obs=y)


Y = jnp.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])


SAMPLERS = {
    "chees": lambda model, **kw: ChEES(
        model, num_chains=64, num_warmup=500, num_samples=250, **kw
    ),
    "chees_blackjax": lambda model, **kw: ChEES(
        model, num_chains=64, num_warmup=500, num_samples=250, warmup="blackjax", **kw
    ),
    "amclmc": lambda model, **kw: AdjustedMCLMC(
        model, num_chains=64, num_warmup=1000, num_samples=500, **kw
    ),
}


def check_means(result, site, true_mean, true_sd, num_sigma=5.0):
    stats = result.summary(sites=[site])[site]
    mean, n_eff = np.asarray(stats["mean"]), np.asarray(stats["n_eff"])
    assert np.all(n_eff > 100), n_eff
    error = np.abs(mean - np.asarray(true_mean)) / (
        np.asarray(true_sd) / np.sqrt(n_eff)
    )
    assert np.all(error < num_sigma), (mean, true_mean, n_eff)
    assert np.all(np.asarray(stats["r_hat"]) < 1.02), stats["r_hat"]
    return stats


@pytest.mark.parametrize("name", SAMPLERS)
def test_correlated_gaussian(name):
    result = SAMPLERS[name](gaussian).run(jax.random.key(0))
    mean, cov = gaussian_posterior()
    sd = jnp.sqrt(jnp.diag(cov))
    stats = check_means(result, "x", mean, sd)
    # standard deviations within 10% (the ESS here is several hundred or more)
    np.testing.assert_allclose(np.asarray(stats["std"]), np.asarray(sd), rtol=0.1)
    draws = result.get_samples()["x"]
    np.testing.assert_allclose(
        np.corrcoef(np.asarray(draws[:, 0]), np.asarray(draws[:, 1]))[0, 1],
        CORR,
        atol=0.03,
    )
    assert int(result.num_divergent) == 0


@pytest.mark.parametrize("name", [s for s in SAMPLERS if s != "amclmc"])
def test_constrained_conjugate(name):
    result = SAMPLERS[name](gamma_poisson).run(jax.random.key(1), Y)
    shape, rate = 2.0 + Y.sum(), 1.0 + len(Y)
    stats = check_means(result, "lam", shape / rate, jnp.sqrt(shape) / rate)
    np.testing.assert_allclose(
        float(stats["std"]), float(jnp.sqrt(shape) / rate), rtol=0.1
    )
    assert float(jnp.min(result.get_samples()["lam"])) > 0.0


def test_result_api():
    result = ChEES(
        gaussian, num_chains=8, num_warmup=100, num_samples=30, thinning=2
    ).run(jax.random.key(2))
    assert isinstance(result, MCMCResult)
    assert (result.num_chains, result.num_samples) == (8, 30)
    assert result.positions["x"].shape == (8, 30, 5)
    flat, grouped = result.get_samples(), result.get_samples(group_by_chain=True)
    assert flat["x"].shape == (240, 5) and grouped["x"].shape == (8, 30, 5)
    np.testing.assert_allclose(flat["x_sum"], flat["x"].sum(-1), rtol=1e-12)
    assert result.acceptance_rate.shape == result.is_divergent.shape == (8, 30)
    assert result.warmup_acceptance_rate.shape == (100,)
    assert bool(jnp.all(result.num_integration_steps >= 2))  # two transitions per draw
    assert {"step_size", "num_leapfrog_steps", "inverse_mass_matrix"} <= set(
        result.parameters
    )
    predictive = Predictive(gaussian, posterior_samples=flat, return_sites=["x_sum"])
    assert predictive(jax.random.key(3))["x_sum"].shape == (240,)


def test_init_from_results_and_into_smc():
    def reference(y):
        lam = numpyro.sample("lam", dist.Gamma(2.0, 1.0))
        numpyro.sample("y", dist.Poisson(lam), obs=y[:5])

    first = ChEES(
        reference, num_chains=16, num_warmup=200, num_samples=64, thinning=2
    ).run(jax.random.key(4), Y)
    # MCMC restarted from MCMC draws
    again = ChEES(
        gamma_poisson, num_chains=16, num_warmup=200, num_samples=50, init=first
    ).run(jax.random.key(5), Y)
    assert again.positions["lam"].shape == (16, 50)
    # MCMC draws of the reference posterior seed a tempered path to the model:
    # log_Z is log Z(model) - log Z(reference), known in closed form here
    path = TemperedSMC(
        gamma_poisson,
        reference=reference,
        init=first,
        num_particles=512,
        num_independent_runs=2,
    ).run(jax.random.key(6), Y)

    def log_evidence(y):
        a, b = 2.0, 1.0
        post_a, post_b = a + y.sum(), b + len(y)
        return (
            a * jnp.log(b)
            - jax.scipy.special.gammaln(a)
            + jax.scipy.special.gammaln(post_a)
            - post_a * jnp.log(post_b)
            - jnp.sum(jax.scipy.special.gammaln(y + 1.0))
        )

    expected = log_evidence(Y) - log_evidence(Y[:5])
    np.testing.assert_allclose(np.asarray(path.log_Z), float(expected), atol=0.05)


def test_validation():
    with pytest.raises(ValueError, match="num_chains"):
        ChEES(gaussian, num_chains=1)

    def improper():
        numpyro.sample("x", dist.ImproperUniform(dist.constraints.real, (), ()))
        numpyro.factor("f", 0.0)

    with pytest.raises(ValueError, match="improper"):
        ChEES(improper, num_chains=4, init="prior").run(jax.random.key(0))
    # the default start needs no prior draws
    result = ChEES(improper, num_chains=4, num_warmup=10, num_samples=5).run(
        jax.random.key(0)
    )
    assert result.positions["x"].shape == (4, 5)


def test_adjusted_mclmc_rejects_one_dimension():
    with pytest.raises(ValueError, match="at least 2"):
        AdjustedMCLMC(gamma_poisson, num_chains=8, num_warmup=50, num_samples=10).run(
            jax.random.key(0), Y
        )
