"""ChEES outlier detection and the opt-in restart of stuck chains."""

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from test_mcmc import gaussian

from numpyro_blackjax_samplers import ChEES
from numpyro_blackjax_samplers.mcmc._run import outlier_chains, restart_outliers


def small_hierarchical(groups=20, per_group=20, seed=1):
    """24-D hierarchical regression (benchmarks/smc_vs_chees.py)."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), per_group)
    a = 1.0 + 0.7 * rng.normal(size=groups)
    x = rng.normal(size=g.size)
    y = jnp.asarray(a[g] + 0.5 * x + 0.8 * rng.normal(size=g.size))
    g, x = jnp.asarray(g), jnp.asarray(x)

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
        tau = numpyro.sample("tau", dist.HalfNormal(2.0))
        b = numpyro.sample("b", dist.Normal(0.0, 2.0))
        sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
        with numpyro.plate("groups", groups):
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        numpyro.sample("y", dist.Normal(mu + tau * z[g] + b * x, sigma), obs=y)

    return model


def test_outlier_chains():
    lp = jnp.array([-10.0, -11.0, -9.0, -10.5, -12.0, -500.0, jnp.nan, -jnp.inf])
    np.testing.assert_array_equal(outlier_chains(lp, 20.0), [0, 0, 0, 0, 0, 1, 1, 1])


def test_restart_helper():
    positions = {"x": jnp.arange(8.0)[:, None] * jnp.ones((8, 2))}
    flagged = jnp.array([0, 0, 0, 1, 0, 0, 0, 0], bool)
    new, restarted = restart_outliers(jax.random.key(0), positions, flagged, None)
    assert restarted.tolist() == flagged.tolist()
    assert float(new["x"][3, 0]) in {0, 1, 2, 4, 5, 6, 7}
    np.testing.assert_array_equal(
        np.delete(new["x"], 3, 0), np.delete(positions["x"], 3, 0)
    )
    # superchains of 2: the whole group restarts, at one shared healthy point
    new, restarted = restart_outliers(jax.random.key(0), positions, flagged, 2)
    assert restarted.tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
    assert float(new["x"][2, 0]) == float(new["x"][3, 0]) in {0, 1, 4, 5, 6, 7}
    # no healthy majority: nothing moves
    many = jnp.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    new, restarted = restart_outliers(jax.random.key(0), positions, many, None)
    assert not restarted.any()


@pytest.mark.parametrize("restart", ["frozen", True])
def test_trapped_chains_warn_and_restart_fixes(restart):
    # 4 of 32 chains end the first phase at log density -7e4 to -3.5e5
    # (median -529), diverging on every transition: without the restart the
    # shared step size collapses. They have not moved, so the default
    # restarts them too.
    model = small_hierarchical()
    kwargs: dict[str, Any] = dict(
        num_chains=32,
        num_warmup=500,
        num_samples=500,
        mass_matrix="diagonal",
        first_phase="ensemble",
        init="uniform",
    )
    with pytest.warns(UserWarning, match="started sampling"):
        bad = ChEES(model, restart_outliers=False, **kwargs).run(jax.random.key(3))
    assert int(bad.parameters["outliers_at_sampling_start"]) == 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = ChEES(model, restart_outliers=restart, **kwargs).run(jax.random.key(3))
    assert int(good.parameters["restarted_chains"]) == 4
    assert int(good.num_divergent) == 0
    sigma = good.get_samples()["sigma"]
    # NUTS 4 x 5000: 0.831 +- 0.030
    assert abs(float(sigma.mean()) - 0.831) < 0.01
    assert abs(float(sigma.std()) - 0.030) < 0.004


@pytest.mark.parametrize("superchains", [None, 8])
def test_restart_is_a_no_op_when_nothing_is_flagged(superchains):
    runs = [
        ChEES(
            gaussian,
            num_chains=64,
            num_warmup=300,
            num_samples=50,
            restart_outliers=restart,
            superchains=superchains,
        ).run(jax.random.key(0))
        for restart in (False, True, "frozen")
    ]
    for run in runs[1:]:
        assert int(run.parameters["restarted_chains"]) == 0
        np.testing.assert_array_equal(runs[0].positions["x"], run.positions["x"])


def test_equal_modes_are_not_flagged():
    # two separated modes of equal density: chains split between them and
    # must not be treated as outliers
    def bimodal_direct():
        x = numpyro.sample("x", dist.Normal(0.0, 20.0).expand([2]).to_event(1))
        mix = dist.MixtureSameFamily(
            dist.Categorical(jnp.array([0.5, 0.5])),
            dist.MultivariateNormal(jnp.array([[-8.0, 0.0], [8.0, 0.0]]), jnp.eye(2)),
        )
        numpyro.factor("mix", mix.log_prob(x))

    off, on = (
        ChEES(
            bimodal_direct,
            num_chains=64,
            num_warmup=300,
            num_samples=50,
            init="prior",
            restart_outliers=restart,
        ).run(jax.random.key(1))
        for restart in (False, True)
    )
    x = off.get_samples()["x"][:, 0]
    assert (x < 0).mean() > 0.1 and (x > 0).mean() > 0.1  # both modes populated
    assert int(on.parameters["restarted_chains"]) == 0
    np.testing.assert_array_equal(off.positions["x"], on.positions["x"])


def test_restart_needs_first_phase():
    with pytest.raises(ValueError, match="first_phase_fraction"):
        ChEES(gaussian, restart_outliers=True, first_phase_fraction=0.0)
    ChEES(gaussian, first_phase_fraction=0.0)  # the default "frozen" is fine
    with pytest.raises(ValueError, match="frozen"):
        ChEES(gaussian, restart_outliers="all")
