"""ChEES with mass_matrix="within_chain" (mcmc/_chees_warmup.py)."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mixtures import Mixture
from test_mcmc import gaussian, gaussian_posterior

from numpyro_blackjax_samplers import ChEES


def test_within_chain_gaussian():
    result = ChEES(
        gaussian,
        num_chains=64,
        num_warmup=500,
        num_samples=300,
        mass_matrix="within_chain",
    ).run(jax.random.key(0))
    x = np.asarray(result.get_samples()["x"])
    _, cov = gaussian_posterior()
    sd = np.sqrt(np.diag(np.asarray(cov)))
    np.testing.assert_array_less(np.abs(x.mean(0)) / sd, 0.1)
    np.testing.assert_allclose(x.std(0), sd, rtol=0.1)
    np.testing.assert_allclose(
        np.corrcoef(x.T), np.asarray(cov) / np.outer(sd, sd), atol=0.05
    )
    # the metric is the posterior variance, not something wider
    imm = np.asarray(result.parameters["inverse_mass_matrix"])
    np.testing.assert_allclose(imm, sd**2, rtol=0.3)


def test_within_chain_ignores_spread_between_modes():
    # chains split between two modes 8 apart (sd 0.2): the pooled estimate
    # includes the spread between modes and shrinks the step about 10x;
    # within each chain the variance is the mode's own
    mix = Mixture.make(10, [0.5, 0.5])
    kwargs: dict[str, Any] = dict(
        num_chains=64, num_warmup=300, num_samples=50, init="prior"
    )
    pooled, within = (
        ChEES(mix.model, mass_matrix=mm, **kwargs).run(jax.random.key(0))
        for mm in ("diagonal", "within_chain")
    )
    sd = float(mix.posterior_sds[0])
    assert float(jnp.median(within.parameters["inverse_mass_matrix"])) == pytest.approx(
        sd**2, rel=0.3
    )
    assert float(jnp.median(pooled.parameters["inverse_mass_matrix"])) > 10 * sd**2
    assert float(within.parameters["step_size"]) > 4 * float(
        pooled.parameters["step_size"]
    )
    x = np.asarray(within.get_samples()["x"])
    for k in range(2):
        in_mode = np.asarray(mix.assign(x)) == k
        np.testing.assert_allclose(
            x[in_mode].std(0).mean(), mix.posterior_sds[k], rtol=0.05
        )


def test_mass_matrix_validation():
    with pytest.raises(ValueError, match="within_chain"):
        ChEES(gaussian, mass_matrix="dense")
