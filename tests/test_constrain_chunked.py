"""CompiledModel.constrain works in chunks: same values, bounded memory."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer.util import constrain_fn

from numpyro_blackjax_samplers import compile_model
from numpyro_blackjax_samplers import model as model_module


def regression(x, y):
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([3]).to_event(1))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    numpyro.deterministic("beta_norm", jnp.linalg.norm(beta))
    numpyro.sample("y", dist.Normal(x @ beta, sigma), obs=y)


def test_chunked_matches_vmapped(monkeypatch):
    monkeypatch.setattr(model_module, "CONSTRAIN_BATCH_SIZE", 64)
    x = jax.random.normal(jax.random.key(0), (50, 3))
    y = x @ jnp.array([1.0, -0.5, 0.2])
    compiled = compile_model(regression, (x, y))
    n = 1000  # not a multiple of the chunk size
    positions = {
        "beta": jax.random.normal(jax.random.key(1), (n, 3)),
        "sigma": jax.random.normal(jax.random.key(2), (n,)),
    }
    got = compiled.constrain(positions)
    want = constrain_fn(
        regression, (x, y), {}, positions, return_deterministic=True, batch_ndims=1
    )
    assert set(got) == {"beta", "sigma", "beta_norm"}
    for k in want:
        np.testing.assert_allclose(got[k], want[k], rtol=1e-12)
