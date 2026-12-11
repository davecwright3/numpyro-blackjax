"""NestedSampling against analytic evidences and posteriors."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from mixtures import Mixture

from numpyro_blackjax import ChEES, NestedSampling

Y = jnp.array([0.3, -1.2, 2.1, 0.8, 1.5])
PRIOR_SD = 3.0


def conjugate(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, PRIOR_SD))
    numpyro.sample("y", dist.Normal(mu, 1.0), obs=y)


def exact():
    n = Y.size
    cov = jnp.eye(n) + PRIOR_SD**2 * jnp.ones((n, n))
    log_Z = jax.scipy.stats.multivariate_normal.logpdf(Y, jnp.zeros(n), cov)
    var = 1 / (1 / PRIOR_SD**2 + n)
    return float(log_Z), float(var * Y.sum()), float(np.sqrt(var))


@pytest.mark.slow
def test_conjugate_evidence_and_posterior():
    log_Z, mean, sd = exact()
    errors, reported = [], []
    for seed in range(4):
        r = NestedSampling(conjugate, num_live=500).run(jax.random.key(seed), Y)
        errors.append(float(r.log_Z) - log_Z)
        reported.append(float(r.log_Z_err))
        assert not r.reached_max_steps
    # the mean of 4 runs, against their reported error
    assert abs(np.mean(errors)) < 3 * np.mean(reported) / 2 + 0.02
    mu = r.get_samples(jax.random.key(9), 4000)["mu"]
    assert abs(float(mu.mean()) - mean) < 0.05
    assert abs(float(mu.std()) - sd) < 0.04
    samples, log_w = r.get_weighted_samples()
    np.testing.assert_allclose(
        float(jax.scipy.special.logsumexp(log_w)), 0.0, atol=1e-9
    )
    assert samples["mu"].shape == log_w.shape


def test_bimodal_mode_weights():
    mix = Mixture.make(dim=2, posterior_weights=[0.8, 0.2])
    r = NestedSampling(mix.model, num_live=500).run(jax.random.key(0))
    x = r.get_samples(jax.random.key(1), 4000)["x"]
    weight = float(np.asarray(mix.mode_fractions(np.asarray(x)[None]))[0, 0])
    assert abs(weight - 0.8) < 0.05
    assert abs(float(r.log_Z) - mix.log_Z) < 4 * float(r.log_Z_err) + 0.05


def test_print_summary_and_init_for_chees(capsys):
    r = NestedSampling(conjugate, num_live=200).run(jax.random.key(0), Y)
    r.print_summary()
    assert "log Z" in capsys.readouterr().out
    result = ChEES(conjugate, num_chains=8, num_warmup=100, num_samples=50, init=r).run(
        jax.random.key(1), Y
    )
    assert np.all(np.isfinite(np.asarray(result.get_samples()["mu"])))


def test_invalid_settings():
    with pytest.raises(ValueError, match="num_delete"):
        NestedSampling(conjugate, num_live=10, num_delete=10)
    with pytest.raises(ValueError, match="dlogZ"):
        NestedSampling(conjugate, dlogZ=0.0)
