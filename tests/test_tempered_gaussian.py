"""Tempered SMC against conjugate Gaussian models with analytic answers."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from numpyro_blackjax import TemperedSMC, hmc_mutation

PRIOR_SD = 3.0
NUM_OBS = 20
NUM_RUNS = 12
NUM_PARTICLES = 1000


def gaussian_model(y):
    dim = y.shape[1]
    mu = numpyro.sample("mu", dist.Normal(0.0, PRIOR_SD).expand([dim]).to_event(1))
    numpyro.sample("y", dist.Normal(mu, 1.0).to_event(1), obs=y)


def analytic(y):
    n = y.shape[0]
    post_var = 1.0 / (1.0 / PRIOR_SD**2 + n)
    post_mean = post_var * y.sum(0)
    marginal = dist.MultivariateNormal(
        jnp.zeros(n), jnp.eye(n) + PRIOR_SD**2 * jnp.ones((n, n))
    )
    log_Z = sum(marginal.log_prob(y[:, j]) for j in range(y.shape[1]))
    return post_mean, post_var, log_Z


def data(dim):
    return 1.0 + jax.random.normal(jax.random.key(0), (NUM_OBS, dim))


def check(result, y, *, moment_tol=5.0):
    post_mean, post_var, log_Z = analytic(y)
    assert not bool(jnp.any(result.reached_max_steps))

    # per-run moments -> mean over runs. The error bar is the larger of the
    # scatter between runs and the i.i.d. sampling error, since the scatter of
    # a dozen runs is itself noisy.
    num_runs, num_particles = result.num_runs, result.particles["mu"].shape[1]
    mu = result.get_samples()["mu"].reshape(num_runs, num_particles, y.shape[1])
    iid = np.sqrt(1.0 / (num_runs * num_particles))
    for stat, truth, iid_error in (
        (mu.mean(1), post_mean, np.sqrt(post_var) * iid),
        (mu.var(1), post_var, post_var * np.sqrt(2.0) * iid),
    ):
        scatter = stat.std(0, ddof=1) / np.sqrt(num_runs)
        standard_error = jnp.maximum(scatter, iid_error)
        assert jnp.all(jnp.abs(stat.mean(0) - truth) < moment_tol * standard_error)

    errors = result.log_Z - log_Z
    standard_error = errors.std(ddof=1) / np.sqrt(result.num_runs)
    assert abs(float(errors.mean())) < 3.0 * float(standard_error) + 0.01
    assert abs(float(result.log_Z_mean - log_Z)) < 3.0 * float(standard_error) + 0.01
    np.testing.assert_allclose(result.log_Z_std, errors.std(ddof=1))


@pytest.mark.parametrize("dim", [1, pytest.param(10, marks=pytest.mark.slow)])
@pytest.mark.parametrize(
    "metric", ["fisher_diag", "variance_diag", "score_diag", "dense"]
)
def test_moments_and_evidence(dim, metric):
    y = data(dim)
    smc = TemperedSMC(
        gaussian_model,
        num_particles=NUM_PARTICLES,
        mutation=hmc_mutation(metric),
        num_independent_runs=NUM_RUNS,
    )
    check(smc.run(jax.random.key(1), y), y)


@pytest.mark.slow
def test_dense_metric_evidence_needs_cross_fitting():
    """Regression test for the evidence bias that motivates ``cross_fit=True``."""
    y = data(30)
    _, _, log_Z = analytic(y)
    num_runs = 16

    def bias(cross_fit):
        result = TemperedSMC(
            gaussian_model,
            num_particles=1000,
            mutation=hmc_mutation("dense", cross_fit=cross_fit, global_move=None),
            num_independent_runs=num_runs,
        ).run(jax.random.key(2), y)
        errors = result.log_Z - log_Z
        return float(errors.mean()), float(errors.std(ddof=1) / np.sqrt(num_runs))

    biased, biased_se = bias(False)
    fixed, fixed_se = bias(True)
    assert biased < -3.0 * biased_se
    assert abs(fixed) < 3.0 * fixed_se + 0.03
    assert abs(fixed) < abs(biased)


def test_batch_size_gives_the_same_answer():
    y = data(3)
    kwargs = dict(num_particles=600, num_independent_runs=NUM_RUNS)
    full = TemperedSMC(gaussian_model, **kwargs).run(jax.random.key(3), y)
    batched = TemperedSMC(gaussian_model, batch_size=128, **kwargs).run(
        jax.random.key(3), y
    )
    check(batched, y)
    # same keys, same arithmetic up to batching: results agree closely
    np.testing.assert_allclose(batched.log_Z, full.log_Z, rtol=1e-8)


def test_histories_and_final_state():
    y = data(5)
    result = TemperedSMC(
        gaussian_model, num_particles=500, num_independent_runs=3, max_steps=100
    ).run(jax.random.key(4), y)

    assert result.particles["mu"].shape == (3, 500, 5)
    assert result.get_samples()["mu"].shape == (1500, 5)
    assert result.get_samples(run=1)["mu"].shape == (500, 5)
    for r in range(3):
        n = int(result.num_steps[r])
        schedule = result.history.tempering_schedule[r]
        assert schedule[n - 1] == 1.0
        assert jnp.all(jnp.diff(schedule[:n]) > 0.0)
        assert jnp.all(jnp.isnan(schedule[n:]))
        np.testing.assert_allclose(
            jnp.sum(result.history.log_Z_increments[r, :n]), result.log_Z[r], rtol=1e-12
        )
        # final particles are distinct: they were moved at lambda = 1
        assert len(np.unique(np.asarray(result.particles["mu"][r, :, 0]))) > 450


def test_higher_target_ess_takes_more_steps():
    y = data(5)
    steps = [
        int(
            TemperedSMC(gaussian_model, num_particles=400, target_ess=t)
            .run(jax.random.key(5), y)
            .num_steps[0]
        )
        for t in (0.5, 0.9)
    ]
    assert steps[0] < steps[1]


def test_max_steps_warns_and_flags():
    y = data(5)
    smc = TemperedSMC(gaussian_model, num_particles=200, max_steps=3)
    with pytest.warns(UserWarning, match="max_steps=3"):
        result = smc.run(jax.random.key(6), y)
    assert bool(result.reached_max_steps[0])
    assert int(result.num_steps[0]) == 3
    assert float(result.history.tempering_schedule[0, 2]) < 1.0


def test_invalid_target_ess():
    with pytest.raises(ValueError, match="target_ess"):
        TemperedSMC(gaussian_model, target_ess=1.0)
