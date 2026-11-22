"""PersistentSMC: analytic Gaussian answers, agreement with Blackjax's
weight formulas, centring, and termination."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest
from blackjax.smc.persistent_sampling import compute_log_persistent_weights
from mixtures import Mixture
from test_tempered_gaussian import analytic, data, gaussian_model

from numpyro_blackjax_samplers import PersistentSMC
from numpyro_blackjax_samplers.smc import persistent_step

NUM_RUNS = 12


def run(model, *args, **kwargs):
    kwargs.setdefault("num_particles", 500)
    kwargs.setdefault("num_independent_runs", NUM_RUNS)
    kwargs.setdefault("max_steps", 60)
    return PersistentSMC(model, **kwargs).run(jax.random.key(kwargs.pop("seed", 1)), *args)


@pytest.mark.parametrize("dim", [1, 10])
def test_moments_and_evidence(dim):
    y = data(dim)
    post_mean, post_var, log_Z = analytic(y)
    result = run(gaussian_model, y)
    assert not bool(jnp.any(result.reached_max_steps))

    means, variances = [], []
    for r in range(NUM_RUNS):
        samples, log_w = result.weighted_samples(r)
        w = jnp.exp(log_w)[:, None]
        mu = samples["mu"]
        m = jnp.sum(w * mu, 0)
        means.append(m)
        variances.append(jnp.sum(w * (mu - m) ** 2, 0))
    means, variances = np.array(means), np.array(variances)
    ess = float(jnp.min(result.final_ess))
    for stat, truth, iid in (
        (means, post_mean, np.sqrt(post_var / (NUM_RUNS * ess))),
        (variances, post_var, post_var * np.sqrt(2.0 / (NUM_RUNS * ess))),
    ):
        se = np.maximum(stat.std(0, ddof=1) / np.sqrt(NUM_RUNS), iid)
        assert np.all(np.abs(stat.mean(0) - truth) < 5.0 * se)

    errors = np.asarray(result.log_Z) - log_Z
    se = errors.std(ddof=1) / np.sqrt(NUM_RUNS)
    assert abs(errors.mean()) < 3.0 * se + 0.01


def test_weights_match_blackjax():
    """Our incremental denominators and centring reproduce Blackjax's Eqs. 14-16."""
    y = data(3)
    from numpyro_blackjax_samplers import compile_model, hmc_mutation

    compiled = compile_model(gaussian_model, (y,))
    mutation = hmc_mutation(global_move=None)
    n, rows0 = 300, persistent_step.num_initial_rows(2.0)
    state = persistent_step.init(
        compiled.sample_prior(jax.random.key(0), rows0 * n),
        compiled.loglikelihood_fn,
        compiled.logprior_fn,
        mutation,
        num_initial_rows=rows0,
        max_steps=10,
    )
    kernel = jax.jit(
        persistent_step.build_kernel(compiled.logprior_fn, compiled.loglikelihood_fn, mutation)
    )
    for i in range(5):
        state, info = kernel(jax.random.key(10 + i), state)

    t = int(state.num_rows)
    ell = state.loglikelihood[:t] + state.centre
    log_Z = state.log_Z[:t] + state.tempering_schedule[:t] * state.centre
    for lam in (state.tempering_param, 1.0):
        schedule = jnp.concatenate([state.tempering_schedule[:t], jnp.array([lam])])
        expected, expected_log_Z = compute_log_persistent_weights(
            jnp.concatenate([ell, jnp.zeros((1, n))]),
            jnp.concatenate([log_Z, jnp.zeros(1)]),
            schedule,
            t,
            normalize_to_one=True,
        )
        ours = persistent_step.log_weights(state, lam)[:t]
        total = jax.scipy.special.logsumexp(ours)
        np.testing.assert_allclose(ours - total, expected[:t], atol=1e-9)
        np.testing.assert_allclose(
            total - jnp.log(t * n) + lam * state.centre, expected_log_Z, atol=1e-9
        )
    # the log Z recorded for the last step is Blackjax's estimate at that step
    np.testing.assert_allclose(info.log_Z, log_Z[t - 1], atol=1e-9)


def test_large_likelihood_offset_is_harmless():
    """Centring: adding 1e6 to log L shifts log Z by exactly 1e6."""
    y = data(3)

    def shifted(y):
        gaussian_model(y)
        numpyro.factor("offset", 1e6)

    kwargs = dict(num_particles=300, num_independent_runs=2, global_move=None)
    plain = run(gaussian_model, y, **kwargs)
    offset = run(shifted, y, **kwargs)
    np.testing.assert_allclose(offset.log_Z - 1e6, plain.log_Z, atol=1e-5)


def test_termination_and_result_shapes():
    y = data(2)
    target_ess = 2.5
    result = run(gaussian_model, y, num_particles=200, num_independent_runs=3, target_ess=target_ess)
    rows0 = persistent_step.num_initial_rows(target_ess)
    assert rows0 == 3
    np.testing.assert_array_equal(result.num_rows, rows0 + result.num_steps)
    assert bool(jnp.all(result.final_ess >= target_ess * 200 * 0.999))
    for r in range(3):
        n = int(result.num_steps[r])
        assert float(result.tempering_schedule[r, n - 1]) == 1.0
        assert jnp.all(jnp.diff(result.tempering_schedule[r, :n]) >= 0.0)
        np.testing.assert_allclose(jnp.sum(jnp.exp(result.log_weights[r])), 1.0, rtol=1e-10)
        samples, log_w = result.weighted_samples(r)
        assert samples["mu"].shape == (int(result.num_rows[r]) * 200, 2)
    assert result.get_samples()["mu"].shape == (600, 2)
    assert result.get_samples(run=1, num_samples=50)["mu"].shape == (50, 2)


def test_max_steps_warns():
    y = data(5)
    with pytest.warns(UserWarning, match="max_steps=2"):
        result = run(gaussian_model, y, num_particles=100, num_independent_runs=1, max_steps=2)
    assert bool(result.reached_max_steps[0])


def test_mixture_weights_with_global_move():
    mixture = Mixture.make(2, [0.8, 0.2])
    result = run(mixture.model, num_particles=1000)
    fractions = np.array(
        [
            np.sum(np.exp(lw) * (np.asarray(mixture.assign(s["x"])) == 0))
            for s, lw in (result.weighted_samples(r) for r in range(NUM_RUNS))
        ]
    )
    err = fractions - 0.8
    assert np.sqrt(np.mean(err**2)) < 1.6 * np.sqrt(0.16 / 1000)
    lz = np.asarray(result.log_Z) - mixture.log_Z
    assert abs(lz.mean()) < 4 * lz.std(ddof=1) / np.sqrt(NUM_RUNS) + 0.01
