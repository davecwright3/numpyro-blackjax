"""Superchain starting layout for nested R-hat (computed by ArviZ)."""

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_mcmc import gaussian

from numpyro_blackjax import AdjustedMCLMC, ChEES, compile_model
from numpyro_blackjax.mcmc._run import starting_positions


def nested_rhat(result, method="rank"):
    samples = {
        k: np.asarray(v) for k, v in result.get_samples(group_by_chain=True).items()
    }
    out = az.rhat_nested(
        samples, superchain_ids=list(result.superchain_ids), method=method
    )
    return max(float(np.max(np.asarray(v))) for v in out.values())


@pytest.mark.parametrize("init", ["uniform", "prior"])
def test_layout(init):
    compiled = compile_model(gaussian)
    x = starting_positions(compiled, init, jax.random.key(0), 16, superchains=4)["x"]
    assert x.shape == (16, 5)
    groups = x.reshape(4, 4, 5)
    np.testing.assert_array_equal(groups, jnp.broadcast_to(groups[:, :1], groups.shape))
    assert len({tuple(np.asarray(g[0])) for g in groups}) == 4


@pytest.mark.slow
def test_converged_and_unconverged():
    def run(warmup, samples=10):
        return ChEES(
            gaussian,
            num_chains=256,
            superchains=16,
            num_warmup=warmup,
            num_samples=samples,
            init="prior",
        ).run(jax.random.key(0))

    converged = run(500)
    np.testing.assert_array_equal(
        converged.superchain_ids, np.repeat(np.arange(16), 16)
    )
    assert converged.superchain_size == 16
    assert nested_rhat(converged) < 1.05
    assert nested_rhat(run(10)) > 1.5
    # ArviZ needs at least 4 draws per chain (NaN below that, any method)
    assert nested_rhat(run(500, samples=4)) < 1.05
    assert np.isnan(nested_rhat(run(500, samples=3), method="identity"))


def test_adjusted_mclmc_and_defaults():
    result = AdjustedMCLMC(
        gaussian, num_chains=32, superchains=4, num_warmup=100, num_samples=10
    ).run(jax.random.key(1))
    assert result.superchain_size == 8
    assert (
        ChEES(gaussian, num_chains=8, num_warmup=20, num_samples=5)
        .run(jax.random.key(2))
        .superchain_ids
        is None
    )


@pytest.mark.parametrize("superchains", [1, 3, 32])
def test_validation(superchains):
    with pytest.raises(ValueError, match="superchains"):
        ChEES(gaussian, num_chains=32, superchains=superchains)
