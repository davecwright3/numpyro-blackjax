"""Export of MCMC results to ArviZ through arviz.from_numpyro."""

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import log_likelihood

from numpyro_blackjax import AdjustedMCLMC, ChEES, NestedSampling, TemperedSMC
from numpyro_blackjax.model import ModelCall

Y = jnp.array([0.3, -1.2, 2.1, 0.8])
SCALE = 1.5


def model(y, scale=1.0):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    with numpyro.plate("g", y.shape[0]):
        theta = numpyro.sample("theta", dist.Normal(mu, sigma))
        numpyro.sample("y", dist.Normal(theta, scale), obs=y)


SAMPLERS = {"chees": ChEES, "amclmc": AdjustedMCLMC}


def run(name, key=0, **kw):
    kw = {"num_chains": 8, "num_warmup": 100, "num_samples": 20, "init": "prior"} | kw
    # scale goes in as a keyword, so the adapter must carry model kwargs
    return SAMPLERS[name](model, **kw).run(jax.random.key(key), Y, scale=SCALE)


@pytest.mark.parametrize("name", SAMPLERS)
def test_posterior_and_observed(name):
    result = run(name)
    tree = az.from_numpyro(result.to_arviz_adapter())
    post = tree["posterior"]
    samples = result.get_samples(group_by_chain=True)
    assert set(post.data_vars) == set(samples)
    for site, value in samples.items():
        np.testing.assert_array_equal(post[site].values, np.asarray(value))
    assert post["theta"].dims == ("chain", "draw", "g")
    np.testing.assert_array_equal(tree["observed_data"]["y"].values, np.asarray(Y))


@pytest.mark.parametrize("name", SAMPLERS)
def test_log_likelihood(name):
    result = run(name, key=1)
    tree = az.from_numpyro(result.to_arviz_adapter(), log_likelihood=True)
    expected = log_likelihood(
        model,
        result.get_samples(group_by_chain=True),
        Y,
        scale=SCALE,
        batch_ndims=2,
    )["y"]
    np.testing.assert_array_equal(
        tree["log_likelihood"]["y"].values, np.asarray(expected)
    )


@pytest.mark.parametrize("name", SAMPLERS)
@pytest.mark.parametrize("extra", [(), ("lp",)])
def test_sample_stats(name, extra):
    result = run(name, key=2, extra_fields=extra)
    stats = az.from_numpyro(result.to_arviz_adapter())["sample_stats"]
    expected = {
        "acceptance_rate": result.acceptance_rate,
        "diverging": result.is_divergent,
        "n_steps": result.num_integration_steps,
    }
    if extra:
        expected["lp"] = result.extra_fields["lp"]
    assert set(stats.data_vars) == set(expected)
    for name_, value in expected.items():
        assert stats[name_].dims == ("chain", "draw")
        np.testing.assert_array_equal(stats[name_].values, np.asarray(value))


# --- tempered SMC and nested sampling ---


@pytest.fixture(scope="module")
def nested():
    return NestedSampling(model, num_live=200).run(jax.random.key(4), Y, scale=SCALE)


@pytest.fixture(scope="module")
def smc():
    return TemperedSMC(model, num_particles=256, num_independent_runs=2).run(
        jax.random.key(5), Y, scale=SCALE
    )


def test_nested_group_by_chain(nested):
    key = jax.random.key(6)
    flat = nested.get_samples(key, 50)
    grouped = nested.get_samples(key, 50, group_by_chain=True)
    for site, value in flat.items():
        np.testing.assert_array_equal(
            np.asarray(grouped[site]), np.asarray(value)[None]
        )


def test_nested_posterior(nested):
    key = jax.random.key(7)
    post = az.from_numpyro(nested.to_arviz_adapter(key, 50))["posterior"]
    samples = nested.get_samples(key, 50, group_by_chain=True)
    assert set(post.data_vars) == set(samples)
    for site, value in samples.items():
        np.testing.assert_array_equal(post[site].values, np.asarray(value))
    assert post["theta"].dims == ("chain", "draw", "g")
    assert post.sizes["chain"] == 1
    default = az.from_numpyro(nested.to_arviz_adapter())["posterior"]
    assert default.sizes["draw"] == max(int(nested.ess), 1)


def test_nested_log_likelihood(nested):
    key = jax.random.key(8)
    tree = az.from_numpyro(nested.to_arviz_adapter(key, 50), log_likelihood=True)
    expected = log_likelihood(
        model,
        nested.get_samples(key, 50, group_by_chain=True),
        Y,
        scale=SCALE,
        batch_ndims=2,
    )["y"]
    np.testing.assert_array_equal(
        tree["log_likelihood"]["y"].values, np.asarray(expected)
    )
    np.testing.assert_array_equal(tree["observed_data"]["y"].values, np.asarray(Y))


@pytest.mark.parametrize("run", [None, 1])
def test_smc_posterior(smc, run):
    post = az.from_numpyro(smc.to_arviz_adapter(run))["posterior"]
    samples = smc.get_samples(run)
    assert set(post.data_vars) == set(samples)
    for site, value in samples.items():
        np.testing.assert_array_equal(post[site].values, np.asarray(value))
    assert post["theta"].dims == ("sample", "g")


def test_smc_log_likelihood(smc):
    tree = az.from_numpyro(smc.to_arviz_adapter(), log_likelihood=True)
    expected = log_likelihood(model, smc.get_samples(), Y, scale=SCALE, batch_ndims=1)[
        "y"
    ]
    np.testing.assert_array_equal(
        tree["log_likelihood"]["y"].values, np.asarray(expected)
    )
    np.testing.assert_array_equal(tree["observed_data"]["y"].values, np.asarray(Y))


@pytest.mark.parametrize("run", [None, 0])
def test_smc_max_steps_raises(run):
    with pytest.warns(UserWarning, match="max_steps"):
        result = TemperedSMC(
            model, num_particles=64, num_independent_runs=2, max_steps=1
        ).run(jax.random.key(9), Y, scale=SCALE)
    runs = "0, 1" if run is None else "0"
    with pytest.raises(ValueError, match=rf"Run\(s\) \[{runs}\] stopped at max_steps"):
        result.to_arviz_adapter(run)


def broad(y, scale=1.0):
    model(y, scale=2.0 * scale)


def test_smc_with_reference_exports_the_target():
    stage1 = TemperedSMC(broad, num_particles=128).run(
        jax.random.key(10), Y, scale=SCALE
    )
    result = TemperedSMC(model, reference=broad, init=stage1, num_particles=128).run(
        jax.random.key(11), Y, scale=SCALE
    )
    tree = az.from_numpyro(result.to_arviz_adapter(), log_likelihood=True)
    expected = log_likelihood(
        model, result.get_samples(), Y, scale=SCALE, batch_ndims=1
    )["y"]
    np.testing.assert_array_equal(
        tree["log_likelihood"]["y"].values, np.asarray(expected)
    )


@pytest.mark.parametrize("name", ["chees", "amclmc", "smc", "nested"])
def test_model_call(name, request):
    result = request.getfixturevalue(name) if name in ("smc", "nested") else run(name)
    call = result.model_call
    assert isinstance(call, ModelCall)
    assert call.model is model
    assert call.args[0] is Y
    assert call.kwargs == {"scale": SCALE}
    assert not hasattr(result, "model")
