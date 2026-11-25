"""Phase 5: tempering from a reference posterior to the model's posterior."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from test_tempered_gaussian import PRIOR_SD, data

from numpyro_blackjax_samplers import TemperedSMC, compile_model
from numpyro_blackjax_samplers.model import compile_path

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
