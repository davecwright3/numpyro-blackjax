"""Optional per-draw stats of the ensemble MCMC samplers (extra_fields)."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer.util import potential_energy

from numpyro_blackjax import AdjustedMCLMC, ChEES

Y = jnp.array([0.3, -1.2, 2.1, 0.8])


def model(y):
    # sigma is constrained, so lp must include the log-Jacobian of its transform
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    with numpyro.plate("g", y.shape[0]):
        theta = numpyro.sample("theta", dist.Normal(mu, sigma))
        numpyro.sample("y", dist.Normal(theta, 1.0), obs=y)


SAMPLERS = {
    "chees": ChEES,
    "amclmc": AdjustedMCLMC,
}


def make(name, **kw):
    kw = {"num_chains": 8, "num_warmup": 100, "num_samples": 20, "init": "prior"} | kw
    return SAMPLERS[name](model, **kw)


@pytest.mark.parametrize("name", SAMPLERS)
def test_default_records_nothing(name):
    result = make(name).run(jax.random.key(0), Y)
    assert result.extra_fields == {}


@pytest.mark.parametrize("name", SAMPLERS)
def test_recording_does_not_change_draws(name):
    plain = make(name).run(jax.random.key(1), Y)
    recorded = make(name, extra_fields=("lp",)).run(jax.random.key(1), Y)
    for a, b in zip(
        jax.tree.leaves(plain.positions),
        jax.tree.leaves(recorded.positions),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(plain.acceptance_rate, recorded.acceptance_rate)
    np.testing.assert_array_equal(plain.is_divergent, recorded.is_divergent)
    np.testing.assert_array_equal(
        plain.num_integration_steps, recorded.num_integration_steps
    )


def numpyro_lp(result):
    # minus NumPyro's potential energy at each unconstrained draw, computed
    # independently of the sampler's own log density
    flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), result.positions)
    pe = jax.vmap(lambda p: potential_energy(model, (Y,), {}, p))(flat)
    return -np.asarray(pe).reshape(result.num_chains, result.num_samples)


@pytest.mark.parametrize("name", SAMPLERS)
def test_lp_matches_numpyro(name):
    result = make(name, extra_fields=("lp",)).run(jax.random.key(2), Y)
    assert set(result.extra_fields) == {"lp"}
    # float64 sums of the same terms in a different order: 1e-10 is far above
    # rounding (about 1e-15) and far below any real discrepancy, such as a
    # missing log-Jacobian
    np.testing.assert_allclose(
        result.extra_fields["lp"], numpyro_lp(result), rtol=1e-10
    )


@pytest.mark.parametrize("name", SAMPLERS)
def test_lp_with_thinning(name):
    result = make(name, thinning=3, extra_fields=("lp",)).run(jax.random.key(3), Y)
    assert result.extra_fields["lp"].shape == (8, 20)
    np.testing.assert_allclose(
        result.extra_fields["lp"], numpyro_lp(result), rtol=1e-10
    )


@pytest.mark.parametrize("name", SAMPLERS)
@pytest.mark.parametrize("field", ["energy", "foo"])
def test_unknown_field(name, field):
    with pytest.raises(ValueError, match="lp"):
        make(name, extra_fields=(field,))
