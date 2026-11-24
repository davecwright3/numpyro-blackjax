"""Sites with two or more dimensions per chain (Blackjax's ensemble
adaptations assume vectors; see mcmc._run.flatten_if_needed)."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from numpyro_blackjax_samplers import MEADS, ChEES

SCALES = jnp.array([[0.5, 1.0, 2.0], [1.0, 3.0, 0.2]])


def matrix_model():
    numpyro.sample("w", dist.Normal(0.0, SCALES).to_event(2))
    numpyro.sample("s", dist.HalfNormal(1.0))


@pytest.mark.parametrize("sampler", [ChEES, MEADS, "chees_within"])
def test_matrix_site(sampler):
    kwargs: dict[str, Any] = dict(num_chains=64, num_warmup=500, num_samples=200)
    if sampler == "chees_within":
        sampler, kwargs["mass_matrix"] = ChEES, "within_chain"
    if sampler is MEADS:
        kwargs["thinning"] = 4
    result = sampler(matrix_model, **kwargs).run(jax.random.key(0))
    assert result.positions["w"].shape == (64, 200, 2, 3)
    w = result.get_samples()["w"]
    assert w.shape == (64 * 200, 2, 3)
    np.testing.assert_allclose(np.asarray(w.std(0)), np.asarray(SCALES), rtol=0.1)
    np.testing.assert_array_less(np.abs(np.asarray(w.mean(0)) / np.asarray(SCALES)), 0.1)
    s = result.get_samples()["s"]
    np.testing.assert_allclose(float(s.mean()), float(jnp.sqrt(2 / jnp.pi)), rtol=0.06)
