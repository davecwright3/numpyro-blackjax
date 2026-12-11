"""Metric estimators and inner-kernel tuning."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from numpyro_blackjax import TemperedSMC, geometry, hmc_mutation

SCALES = jnp.array([1e-3, 1.0, 1e3])


def gaussian_population(key, cov, num=4000):
    chol = jnp.linalg.cholesky(cov)
    x = jax.random.normal(key, (num, cov.shape[0])) @ chol.T
    grads = -jnp.linalg.solve(cov, x.T).T
    return x, grads


@pytest.mark.parametrize("name", ["variance_diag", "fisher_diag", "score_diag"])
def test_diagonal_estimators_recover_gaussian_variances(name):
    x, grads = gaussian_population(jax.random.key(0), jnp.diag(SCALES**2))
    estimate = geometry.METRIC_ESTIMATORS[name](x, grads)
    np.testing.assert_allclose(estimate, SCALES**2, rtol=0.1)


def test_fisher_diag_is_exact_for_a_gaussian_from_any_sample():
    # the score is linear in x, so Var[x] / Var[grad] has no sampling noise
    x, grads = gaussian_population(jax.random.key(1), jnp.diag(SCALES**2), num=5)
    np.testing.assert_allclose(geometry.fisher_diag(x, grads), SCALES**2, rtol=1e-10)


def test_dense_recovers_covariance_and_stays_positive_definite():
    cov = jnp.array([[1.0, 0.9], [0.9, 1.0]])
    x, grads = gaussian_population(jax.random.key(2), cov)
    np.testing.assert_allclose(geometry.dense(x, grads), cov, atol=0.05)
    # fewer particles than dimensions: still positive definite
    few = jax.random.normal(jax.random.key(3), (5, 20))
    assert jnp.all(jnp.linalg.eigvalsh(geometry.dense(few, few)) > 0.0)


def test_score_diag_ignores_mode_separation():
    """Two unit-width modes 200 apart: the score sees width, the variance sees gap."""
    key_x, key_side = jax.random.split(jax.random.key(4))
    side = jnp.where(jax.random.bernoulli(key_side, 0.5, (4000, 1)), 100.0, -100.0)
    x = side + jax.random.normal(key_x, (4000, 1))
    grads = -(x - side)  # well-separated mixture: score of the local component
    np.testing.assert_allclose(geometry.score_diag(x, grads), 1.0, rtol=0.1)
    np.testing.assert_allclose(geometry.fisher_diag(x, grads), 100.0, rtol=0.1)
    np.testing.assert_allclose(geometry.variance_diag(x, grads), 1e4, rtol=0.1)


def test_unknown_metric_name():
    with pytest.raises(ValueError, match="Unknown metric"):
        geometry.resolve_metric_estimator("nope")


def anisotropic_model(y):
    x = numpyro.sample("x", dist.Normal(0.0, 1e4).expand([3]).to_event(1))
    numpyro.sample("y", dist.Normal(x, SCALES).to_event(1), obs=y)


def correlated_model(precision):
    x = numpyro.sample("x", dist.Normal(0.0, 10.0).expand([2]).to_event(1))
    numpyro.factor("loglike", -0.5 * x @ precision @ x)


@pytest.mark.slow
def test_tuning_on_badly_scaled_target():
    """Scales spanning six orders of magnitude, far narrower than the prior."""
    y = jnp.array([0.5, -2.0, 300.0])
    result = TemperedSMC(
        anisotropic_model, num_particles=1000, num_independent_runs=4
    ).run(jax.random.key(5), y)
    x = result.get_samples()["x"]
    np.testing.assert_allclose(x.std(0), SCALES, rtol=0.05)
    np.testing.assert_allclose((x.mean(0) - y) / SCALES, 0.0, atol=0.1)

    n = int(result.num_steps[0])
    acceptance = result.history.acceptance_rate[0, 2:n]  # after the first steps settle
    assert jnp.all((acceptance > 0.6) & (acceptance < 0.95))
    # step size is in metric-normalised units: it does not track the target's
    # shrinking physical scale, and trajectories do not collapse
    step_size = result.history.step_size[0, 2:n]
    assert float(step_size.max() / step_size.min()) < 3.0
    trajectory = step_size * result.history.num_integration_steps[0, 2:n]
    assert jnp.all(trajectory >= 0.99 * np.pi / 2)
    assert int(result.history.num_divergent[0, :n].sum()) == 0


@pytest.mark.slow
def test_dense_metric_helps_on_correlated_target():
    rho = 0.999
    cov = jnp.array([[1.0, rho], [rho, 1.0]])
    precision = jnp.linalg.inv(cov)

    def final_step_size(metric):
        result = TemperedSMC(
            correlated_model, num_particles=1000, mutation=hmc_mutation(metric)
        ).run(jax.random.key(6), precision)
        x = result.get_samples()["x"]
        np.testing.assert_allclose(jnp.cov(x, rowvar=False), cov, atol=0.15)
        return float(result.history.step_size[0, int(result.num_steps[0]) - 1])

    # with the correlation absorbed by the metric the kernel can take much
    # larger normalised steps
    assert final_step_size("dense") > 2.0 * final_step_size("fisher_diag")


def test_low_rank_metric_runs():
    precision = jnp.linalg.inv(jnp.array([[1.0, 0.99], [0.99, 1.0]]))
    result = TemperedSMC(
        correlated_model,
        num_particles=1000,
        mutation=hmc_mutation(geometry.fisher_low_rank(max_rank=1), global_move=None),
    ).run(jax.random.key(7), precision)
    x = result.get_samples()["x"]
    assert not bool(result.reached_max_steps[0])
    np.testing.assert_allclose(x.std(0), 1.0, rtol=0.1)


def test_block_metric_is_dense_on_named_sites_only():
    # ravel order is sorted by site: a (2,), b (3,), c (1,)
    cov = (
        jnp.eye(6)
        .at[2:5, 2:5]
        .set(jnp.array([[1.0, 0.8, 0.5], [0.8, 1.0, 0.3], [0.5, 0.3, 1.0]]))
    )
    cov = cov.at[0, 1].set(0.7).at[1, 0].set(0.7)  # correlation outside the block
    x, grads = gaussian_population(jax.random.key(7), cov, num=20000)
    position = {"a": jnp.zeros(2), "b": jnp.zeros(3), "c": jnp.zeros(())}
    low_rank = geometry.block(["b"]).bind(position)(x, grads)
    assert low_rank.U.shape == (6, 3)
    sigma = jnp.diag(low_rank.sigma)
    estimate = (
        sigma
        @ (jnp.eye(6) + low_rank.U @ jnp.diag(low_rank.lam - 1.0) @ low_rank.U.T)
        @ sigma
    )
    np.testing.assert_allclose(
        jnp.diag(estimate),
        geometry.fisher_diag(x, grads).at[2:5].set(jnp.diag(estimate)[2:5]),
        rtol=1e-10,
    )
    np.testing.assert_allclose(estimate[2:5, 2:5], cov[2:5, 2:5], atol=0.05)
    off_block = np.ones((6, 6), bool)
    off_block[2:5, 2:5] = False
    off_block[np.diag_indices(6)] = False
    assert np.all(np.asarray(estimate)[off_block] == 0.0)
    with pytest.raises(ValueError, match="unknown sites"):
        geometry.block(["z"]).bind(position)


def test_block_metric_runs_in_smc():
    def model():
        a = numpyro.sample("a", dist.Normal(0.0, 1.0).expand([2]).to_event(1))
        b = numpyro.sample("b", dist.Normal(0.0, 1.0).expand([2]).to_event(1))
        numpyro.sample(
            "y", dist.Normal(a.sum() + b, 0.2).to_event(1), obs=jnp.array([0.5, 1.0])
        )

    result = TemperedSMC(
        model,
        num_particles=500,
        mutation=hmc_mutation(geometry.block(["a"]), global_move=None),
        num_independent_runs=2,
    ).run(jax.random.key(8))
    assert bool(jnp.all(jnp.isfinite(result.log_Z)))
