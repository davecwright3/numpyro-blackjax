"""init="advi" or a NumPyro autoguide: starting points from a guide fitted by SVI."""

import jax
import numpy as np
import pytest
from numpyro.infer.autoguide import AutoDiagonalNormal, AutoLowRankMultivariateNormal
from test_mcmc import gaussian, gaussian_posterior
from test_outliers import small_hierarchical

from numpyro_blackjax_samplers import LAPS, MEADS, ChEES, compile_model
from numpyro_blackjax_samplers.mcmc._run import compile_for_mcmc, starting_positions


def points(init, n=256, superchains=None):
    compiled, logdensity = compile_for_mcmc(gaussian, (), {}, ())
    return starting_positions(
        compiled, init, jax.random.key(0), n, superchains, logdensity, (gaussian, (), {})
    )["x"]


@pytest.mark.parametrize("init", ["advi", AutoDiagonalNormal, AutoLowRankMultivariateNormal])
def test_svi_points_near_posterior(init):
    x = np.asarray(points(init))
    _, cov = gaussian_posterior()
    sd = np.sqrt(np.diag(np.asarray(cov)))
    # starting points need only be near the bulk; mean-field is narrow where
    # the posterior is correlated (conditional sd ~0.44 here)
    np.testing.assert_array_less(np.abs(x.mean(0)) / sd, 0.3)
    np.testing.assert_array_less(x.std(0) / sd, 1.3)
    np.testing.assert_array_less(0.3, x.std(0) / sd)


def test_low_rank_guide_captures_correlation(monkeypatch):
    import numpyro_blackjax_samplers.mcmc._run as run

    monkeypatch.setattr(run, "SVI_STEPS", 10000)
    _, cov = gaussian_posterior()
    sd = np.sqrt(np.diag(np.asarray(cov)))
    corr = np.asarray(cov)[0, 1] / (sd[0] * sd[1])
    x = np.asarray(points(AutoLowRankMultivariateNormal, n=2000))
    assert abs(np.corrcoef(x[:, 0], x[:, 1])[0, 1] - corr) < 0.1
    x = np.asarray(points("advi", n=2000))  # mean-field: none
    assert abs(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) < 0.1


def test_superchain_layout_and_needs_model():
    groups = np.asarray(points("advi", n=16, superchains=4)).reshape(4, 4, 5)
    np.testing.assert_array_equal(groups, np.broadcast_to(groups[:, :1], groups.shape))
    with pytest.raises(ValueError, match="advi"):
        starting_positions(compile_model(gaussian), "advi", jax.random.key(0), 4)


def test_chees_from_advi():
    result = ChEES(small_hierarchical(), num_chains=32, num_warmup=500, num_samples=500,
                   init="advi").run(jax.random.key(3))
    sigma = result.get_samples()["sigma"]
    # NUTS 4 x 5000: 0.831 +- 0.030
    assert abs(float(sigma.mean()) - 0.831) < 0.01
    assert abs(float(sigma.std()) - 0.030) < 0.004


@pytest.mark.parametrize("sampler", [MEADS, LAPS])
def test_other_samplers_accept_svi_init(sampler):
    result = sampler(gaussian, num_chains=16, init=AutoLowRankMultivariateNormal,
                     **({"num_warmup": 50, "num_samples": 10} if sampler is MEADS else {})
                     ).run(jax.random.key(0))
    assert np.all(np.isfinite(np.asarray(result.get_samples()["x"])))
