"""Phase 5: tempering from a reference posterior to the model's posterior."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from test_tempered_gaussian import PRIOR_SD, data

from numpyro_blackjax import TemperedSMC, compile_model
from numpyro_blackjax.model import compile_path

NUM_RUNS = 16
NOISE_REF = 1.6


def model(y, noise=1.0):
    dim = y.shape[1]
    mu = numpyro.sample("mu", dist.Normal(0.0, PRIOR_SD).expand([dim]).to_event(1))
    numpyro.sample("y", dist.Normal(mu, noise).to_event(1), obs=y)


def reference(y):
    model(y, noise=NOISE_REF)


def log_evidence(y, noise):
    n = y.shape[0]
    marginal = dist.MultivariateNormal(
        jnp.zeros(n), noise**2 * jnp.eye(n) + PRIOR_SD**2 * jnp.ones((n, n))
    )
    return float(sum(marginal.log_prob(y[:, j]) for j in range(y.shape[1])))


def test_bayes_factor_against_analytic_and_two_runs():
    sampler = TemperedSMC
    y = data(5)
    log_bf = log_evidence(y, 1.0) - log_evidence(y, NOISE_REF)
    kwargs = dict(num_particles=500, num_independent_runs=NUM_RUNS)

    stage1 = sampler(reference, **kwargs).run(jax.random.key(1), y)
    stage2 = sampler(model, reference=reference, init=stage1, **kwargs).run(
        jax.random.key(2), y
    )
    assert not bool(jnp.any(stage2.reached_max_steps))
    errors = np.asarray(stage2.log_Z) - log_bf
    se = errors.std(ddof=1) / np.sqrt(NUM_RUNS)
    assert abs(errors.mean()) < 3.0 * se + 0.01

    # the direct path is much less noisy than a difference of two evidences
    direct = sampler(model, **kwargs).run(jax.random.key(3), y)
    difference = np.asarray(direct.log_Z) - np.asarray(stage1.log_Z)
    assert errors.std(ddof=1) < 0.5 * difference.std(ddof=1)

    # posterior of the model, reached from the reference
    n = y.shape[0]
    post_var = 1.0 / (1.0 / PRIOR_SD**2 + n)
    mu = stage2.get_samples()["mu"]
    np.testing.assert_allclose(mu.mean(0), post_var * y.sum(0), atol=0.02)
    np.testing.assert_allclose(mu.var(0), post_var, rtol=0.06)


def test_init_from_a_dict_and_mismatched_run_counts():
    y = data(2)
    stage1 = TemperedSMC(reference, num_particles=400, num_independent_runs=3).run(
        jax.random.key(1), y
    )
    pooled = {"mu": stage1.particles["mu"].reshape(-1, 2)}
    for init in (pooled, stage1):
        result = TemperedSMC(
            model,
            reference=reference,
            init=init,
            num_particles=300,
            num_independent_runs=2,
        ).run(jax.random.key(2), y)
        assert result.particles["mu"].shape == (2, 300, 2)
        assert bool(jnp.all(jnp.isfinite(result.log_Z)))


def test_path_densities():
    y = data(3)
    path = compile_path(model, reference, (y,))
    target, ref = compile_model(model, (y,)), compile_model(reference, (y,))
    z = {"mu": jnp.array([0.3, -0.2, 1.0])}

    def joint(m):
        return m.logprior_fn(z) + m.loglikelihood_fn(z)

    np.testing.assert_allclose(path.logprior_fn(z), joint(ref), rtol=1e-12)
    np.testing.assert_allclose(
        path.loglikelihood_fn(z), joint(target) - joint(ref), rtol=1e-12
    )
    for m in (path, target):
        for lam in (0.0, 0.37, 1.0):
            np.testing.assert_allclose(
                m.tempered_logdensity_fn(z, lam),
                m.logprior_fn(z) + lam * m.loglikelihood_fn(z),
                rtol=1e-12,
            )
            g = jax.grad(m.tempered_logdensity_fn)(z, lam)["mu"]
            g_ref = jax.grad(
                lambda x, m=m, lam=lam: m.logprior_fn(x) + lam * m.loglikelihood_fn(x)
            )(z)["mu"]
            np.testing.assert_allclose(g, g_ref, rtol=1e-10)
    with pytest.raises(ValueError, match="init"):
        path.sample_prior(jax.random.key(0), 3)


def test_path_contract_is_checked():
    y = data(2)

    def other_shape(y):
        numpyro.sample("mu", dist.Normal(0.0, 1.0).expand([3]).to_event(1))

    def other_support(y):
        mu = numpyro.sample("mu", dist.HalfNormal(1.0).expand([2]).to_event(1))
        numpyro.sample("y", dist.Normal(mu, 1.0).to_event(1), obs=y)

    with pytest.raises(ValueError, match="same latent sites"):
        compile_path(model, other_shape, (y,))
    with pytest.raises(ValueError, match="different supports"):
        compile_path(model, other_support, (y,))
    with pytest.raises(ValueError, match="together"):
        TemperedSMC(model, reference=reference)


# ---- paths over the union of the latent sites (spec 2026-11-27) ---------------

MU_SD, S_SD = 2.0, 1.5
X = jnp.linspace(-1.0, 1.0, 12)


def model_a(y, counter=None):
    if counter is not None:
        counter["a"] += 1
    mu = numpyro.sample("mu", dist.Normal(0.0, MU_SD))
    numpyro.deterministic("shift_a", mu + 1.0)
    numpyro.sample("y", dist.Normal(mu, 1.0), obs=y)


def model_b(y, counter=None):
    if counter is not None:
        counter["b"] += 1
    mu = numpyro.sample("mu", dist.Normal(0.0, MU_SD))
    s = numpyro.sample("s", dist.Normal(0.0, S_SD))
    numpyro.deterministic("shift_b", mu + s)
    numpyro.sample("y", dist.Normal(mu + s * X, 1.0), obs=y)


def union_data():
    return 0.5 + 0.8 * X + jax.random.normal(jax.random.key(5), X.shape)


def log_normal(y, cov):
    return float(dist.MultivariateNormal(jnp.zeros(len(y)), cov).log_prob(y))


def union_log_bf(y):
    n = len(y)
    cov_a = jnp.eye(n) + MU_SD**2 * jnp.ones((n, n))
    cov_b = cov_a + S_SD**2 * jnp.outer(X, X)
    return log_normal(y, cov_b) - log_normal(y, cov_a)


def test_union_densities():
    y = union_data()
    path = compile_path(model_b, model_a, (y,))
    assert set(path.prototype) == {"mu", "s"}
    assert path.dim == 2
    assert set(path.site_slices) == {"mu", "s"}
    rng = np.random.default_rng(0)
    for mu, s in rng.normal(size=(5, 2)):
        z = {"mu": jnp.asarray(mu), "s": jnp.asarray(s)}
        prior = dist.Normal(0.0, MU_SD).log_prob(mu) + dist.Normal(0.0, S_SD).log_prob(
            s
        )
        loglik_a = dist.Normal(mu, 1.0).log_prob(y).sum()
        loglik_b = dist.Normal(mu + s * X, 1.0).log_prob(y).sum()
        np.testing.assert_allclose(path.logprior_fn(z), prior + loglik_a, rtol=1e-6)
        np.testing.assert_allclose(
            path.loglikelihood_fn(z), loglik_b - loglik_a, rtol=1e-6
        )
        np.testing.assert_allclose(
            path.tempered_logdensity_fn(z, 0.3),
            prior + loglik_a + 0.3 * (loglik_b - loglik_a),
            rtol=1e-6,
        )
    # reference has the extra site: the model side gets that prior instead
    flipped = compile_path(model_a, model_b, (y,))
    z = {"mu": jnp.asarray(0.4), "s": jnp.asarray(-0.7)}
    prior = dist.Normal(0.0, MU_SD).log_prob(0.4) + dist.Normal(0.0, S_SD).log_prob(
        -0.7
    )
    loglik_a = dist.Normal(0.4, 1.0).log_prob(y).sum()
    loglik_b = dist.Normal(0.4 - 0.7 * X, 1.0).log_prob(y).sum()
    np.testing.assert_allclose(flipped.logprior_fn(z), prior + loglik_b, rtol=1e-6)
    np.testing.assert_allclose(
        flipped.loglikelihood_fn(z), loglik_a - loglik_b, rtol=1e-6
    )


def test_union_bayes_factor():
    # Tolerance: 3 standard errors over 16 runs plus 0.01, as in the spec.
    y = union_data()
    stage1 = TemperedSMC(model_a, num_particles=500, num_independent_runs=NUM_RUNS).run(
        jax.random.key(1), y
    )
    stage2 = TemperedSMC(
        model_b,
        reference=model_a,
        init=stage1,
        num_particles=500,
        num_independent_runs=NUM_RUNS,
    ).run(jax.random.key(2), y)
    assert not bool(jnp.any(stage2.reached_max_steps))
    errors = np.asarray(stage2.log_Z) - union_log_bf(y)
    se = errors.std(ddof=1) / np.sqrt(NUM_RUNS)
    assert abs(errors.mean()) < 3.0 * se + 0.01


def test_union_traces_once():
    y = union_data()
    counter = {"a": 0, "b": 0}
    path = compile_path(model_b, model_a, (y, counter))
    counter.update(a=0, b=0)
    z = {"mu": jnp.asarray(0.1), "s": jnp.asarray(0.2)}
    jax.jit(path.tempered_logdensity_fn)(z, 0.5)
    assert counter == {"a": 1, "b": 1}


def test_shape_support_errors():
    y = union_data()

    def bad_shape(y):
        numpyro.sample("mu", dist.Normal(0.0, 1.0).expand([3]).to_event(1))
        numpyro.sample("t", dist.Normal(0.0, 1.0))

    def bad_support(y):
        numpyro.sample("mu", dist.HalfNormal(1.0))
        numpyro.sample("t", dist.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="same latent sites"):
        compile_path(model_a, bad_shape, (y,))
    with pytest.raises(ValueError, match="different supports"):
        compile_path(model_a, bad_support, (y,))


def test_union_init():
    y = union_data()

    class NoSample(dist.Normal):
        def sample(self, *args, **kwargs):
            raise AssertionError("sample was called")

    def b_nosample(y):
        mu = numpyro.sample("mu", NoSample(0.0, MU_SD))
        s = numpyro.sample("s", NoSample(0.0, S_SD))
        numpyro.sample("y", dist.Normal(mu + s * X, 1.0), obs=y)

    full = {"mu": jnp.zeros((200,)), "s": jnp.ones((200,))}
    result = TemperedSMC(
        b_nosample,
        reference=model_a,
        init=full,
        num_particles=200,
    )
    out = result.run(jax.random.key(0), y)
    assert out.particles["s"].shape == (1, 200)

    # missing site is drawn from its prior
    missing = {"mu": jnp.zeros((4000,))}
    out = TemperedSMC(model_b, reference=model_a, init=missing, num_particles=4000).run(
        jax.random.key(0), y
    )
    assert out.particles["s"].shape == (1, 4000)

    def b_improper(y):
        numpyro.sample("mu", dist.Normal(0.0, MU_SD))
        numpyro.sample("s", dist.ImproperUniform(dist.constraints.real, (), ()))

    with pytest.raises(ValueError, match="starting points"):
        TemperedSMC(b_improper, reference=model_a, init=missing, num_particles=50).run(
            jax.random.key(0), y
        )


def test_union_constrain():
    y = union_data()
    path = compile_path(model_b, model_a, (y,))
    z = {"mu": jnp.array([0.3, -1.0]), "s": jnp.array([0.5, 2.0])}
    out = path.constrain(z)
    assert set(out) == {"mu", "s", "shift_a", "shift_b"}
    np.testing.assert_allclose(out["mu"], z["mu"])
    np.testing.assert_allclose(out["s"], z["s"])
    np.testing.assert_allclose(out["shift_a"], z["mu"] + 1.0)
    np.testing.assert_allclose(out["shift_b"], z["mu"] + z["s"])

    def positive_b(y):
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
        numpyro.sample("tau", dist.HalfNormal(1.0))
        numpyro.deterministic("shift_a", mu + 100.0)

    out = compile_path(positive_b, model_a, (y,)).constrain(
        {"mu": jnp.array([0.0]), "tau": jnp.array([0.0])}
    )
    np.testing.assert_allclose(out["tau"], [1.0])  # exp(0)
    np.testing.assert_allclose(out["shift_a"], [100.0])  # model wins
