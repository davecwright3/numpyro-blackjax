"""init="advi": starting points from a mean-field Gaussian fitted by ADVI."""

import jax
import numpy as np
import pytest
from test_mcmc import gaussian, gaussian_posterior
from test_outliers import small_hierarchical

from numpyro_blackjax_samplers import ChEES, compile_model
from numpyro_blackjax_samplers.mcmc._run import advi_positions, compile_for_mcmc, starting_positions


def test_advi_points_near_posterior():
    compiled, logdensity = compile_for_mcmc(gaussian, (), {}, ())
    x = np.asarray(advi_positions(compiled, logdensity, jax.random.key(0), 256)["x"])
    _, cov = gaussian_posterior()
    sd = np.sqrt(np.diag(np.asarray(cov)))
    np.testing.assert_array_less(np.abs(x.mean(0)) / sd, 0.2)
    # mean-field: within a factor ~2 of the marginal sds (narrower where correlated)
    np.testing.assert_array_less(x.std(0) / sd, 1.3)
    np.testing.assert_array_less(0.3, x.std(0) / sd)


def test_advi_superchain_layout_and_needs_logdensity():
    compiled, logdensity = compile_for_mcmc(gaussian, (), {}, ())
    x = starting_positions(compiled, "advi", jax.random.key(0), 16, 4, logdensity)["x"]
    groups = np.asarray(x).reshape(4, 4, 5)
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
