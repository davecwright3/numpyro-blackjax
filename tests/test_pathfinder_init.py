"""init="pathfinder" for the ensemble MCMC samplers."""

import jax
import numpy as np
import pytest
from test_outliers import small_hierarchical

from numpyro_blackjax_samplers import ChEES
from numpyro_blackjax_samplers.mcmc._run import compile_for_mcmc, starting_positions


def positions(init, superchains=None, num_chains=32):
    compiled, logdensity_fn = compile_for_mcmc(small_hierarchical(), (), {}, ())
    return starting_positions(
        compiled, init, jax.random.key(0), num_chains, superchains, logdensity_fn
    ), logdensity_fn


def test_pathfinder_starts_near_the_posterior():
    pf, logdensity_fn = positions("pathfinder")
    uniform, _ = positions("uniform")
    lp_pf = jax.vmap(logdensity_fn)(pf)
    lp_u = jax.vmap(logdensity_fn)(uniform)
    assert np.all(np.isfinite(lp_pf))
    # NUTS posterior: log density about -529 +- 6 (tests/test_outliers.py)
    assert float(np.median(lp_pf)) > -560
    assert float(np.median(lp_pf)) > float(np.median(lp_u)) + 1000
    # draws, not one point: chains differ
    assert len(np.unique(np.asarray(pf["mu"]))) == 32


def test_pathfinder_superchain_layout():
    pf, _ = positions("pathfinder", superchains=4)
    mu = np.asarray(pf["mu"]).reshape(4, 8)
    assert np.all(mu == mu[:, :1])
    assert len(np.unique(mu[:, 0])) == 4


def test_needs_logdensity():
    compiled, _ = compile_for_mcmc(small_hierarchical(), (), {}, ())
    with pytest.raises(ValueError, match="pathfinder"):
        starting_positions(compiled, "pathfinder", jax.random.key(0), 8)


def test_chees_from_pathfinder():
    # the seed whose uniform start leaves 4 chains stuck (tests/test_outliers.py)
    result = ChEES(
        small_hierarchical(),
        num_chains=32,
        num_warmup=500,
        num_samples=500,
        init="pathfinder",
    ).run(jax.random.key(3))
    assert int(result.parameters["outliers_after_first_phase"]) == 0
    sigma = result.get_samples()["sigma"]
    assert abs(float(sigma.mean()) - 0.831) < 0.01
    assert abs(float(sigma.std()) - 0.030) < 0.004
