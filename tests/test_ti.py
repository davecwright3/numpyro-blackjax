"""Thermodynamic integration (devnotes/specs/2026-11-27-thermodynamic-integration.md).

Tiers: unmarked tests are fast; ``slow`` tests are the correctness tier;
``benchmark`` tests run only with ``-m benchmark``. Tolerances of "4 errors"
have a false-failure rate of about 6e-5 each for a calibrated error.
"""

import os
import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from scipy import integrate, stats
from scipy.special import logsumexp
from test_paths import NOISE_REF
from test_paths import log_evidence as path_log_evidence
from test_paths import model as path_model
from test_paths import reference as path_reference
from test_tempered_gaussian import PRIOR_SD, analytic, data, gaussian_model

from numpyro_blackjax import (
    ThermodynamicIntegration,
    ladder_linear,
    ladder_power,
    ladder_sigmoid,
    neyman_ladder,
)
from numpyro_blackjax.model import compile_model
from numpyro_blackjax.results import Tuning
from numpyro_blackjax.ti import estimators, sweep
from numpyro_blackjax.ti.sampler import pilot_start


def run_sweep(
    compiled,
    betas: jax.Array,
    tuning: Tuning,
    rng_key: jax.Array,
    *,
    keep_trace: bool = False,
    jitter_amount: float = 1.0,
    max_leapfrog_steps: int = 1000,
    chain_batch_size: int | None = None,
) -> sweep.SweepState:
    """The whole sweep, compiled once. ``betas`` is not checked here, so a test
    can hold every rung at one beta."""

    @jax.jit
    def run(betas, tuning, rng_key):
        state = sweep.new_state(betas, tuning, rng_key, keep_trace)
        state = sweep.advance(
            compiled,
            state,
            betas.shape[0],
            jitter_amount=jitter_amount,
            max_leapfrog_steps=max_leapfrog_steps,
            chain_batch_size=chain_batch_size,
        )
        return sweep.record_last(compiled, state)

    return run(betas, tuning, rng_key)


def conjugate_posterior(y, beta, noise=1.0):
    """Mean and variance of mu under prior x likelihood^beta (gaussian_model)."""
    n = y.shape[0]
    precision = 1.0 / PRIOR_SD**2 + beta * n / noise**2
    return beta * y.sum(0) / noise**2 / precision, 1.0 / precision


def within(estimate, truth, k=4.0):
    value, error = estimate
    assert np.isfinite(float(error)) and float(error) > 0
    assert abs(float(value) - truth) < k * float(error), (float(value), truth, error)


def test_ladders():
    np.testing.assert_allclose(ladder_linear(5), np.linspace(0, 1, 5), rtol=1e-12)
    u = np.linspace(0, 1, 11)
    np.testing.assert_allclose(
        ladder_power(11, 0.3), stats.beta(0.3, 1.0).ppf(u), rtol=1e-12, atol=1e-300
    )
    for ladder in (ladder_linear(7), ladder_power(50, 0.25), ladder_sigmoid(40)):
        ladder = np.asarray(ladder)
        assert ladder[0] == 0.0 and ladder[-1] == 1.0
        assert np.all(np.diff(ladder) > 0)
    # the sigmoid ladder is denser at both ends than in the middle
    gaps = np.diff(np.asarray(ladder_sigmoid(41)))
    assert gaps[0] < gaps[20] and gaps[-1] < gaps[20]

    bad = (
        [0.0, 0.5, 0.4, 1.0],
        [0.1, 1.0],
        [0.0, 0.5],
        [0.0, 0.0, 1.0],
        [[0.0, 1.0]],
        1,
    )
    for ladder in bad:
        with pytest.raises(ValueError, match="ladder"):
            ThermodynamicIntegration(gaussian_model, num_chains=2, ladder=ladder)


def hand_tuning(dim=3):
    betas = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    step = jnp.array([0.5, 0.3, 0.2, 0.15, 0.1])
    imm = jnp.stack(
        [jnp.linspace(1.0, 3.0, dim) * s for s in (4.0, 2.0, 1.0, 0.5, 0.2)]
    )
    length = jnp.array([3.0, 2.0, 1.5, 1.0, 1.2])
    zeros = jnp.zeros((1, dim))
    return Tuning(betas, step, imm, length, zeros, zeros, jnp.zeros(()))


def test_interpolation():
    tuning = hand_tuning()
    for p, beta in enumerate(tuning.betas):
        step, imm, length = sweep.interpolate_settings(tuning, beta)
        np.testing.assert_allclose(step, tuning.step_size[p], rtol=1e-12)
        np.testing.assert_allclose(imm, tuning.inverse_mass_matrix[p], rtol=1e-12)
        np.testing.assert_allclose(length, tuning.trajectory_length[p], rtol=1e-12)
    for p in range(len(tuning.betas) - 1):
        for frac in (0.1, 0.5, 0.9):
            beta = tuning.betas[p] + frac * (tuning.betas[p + 1] - tuning.betas[p])
            got = sweep.interpolate_settings(tuning, beta)
            pilots = (
                tuning.step_size,
                tuning.inverse_mass_matrix,
                tuning.trajectory_length,
            )
            for value, pilot in zip(got, pilots, strict=True):
                lo = jnp.minimum(pilot[p], pilot[p + 1])
                hi = jnp.maximum(pilot[p], pilot[p + 1])
                assert bool(jnp.all((value >= lo) & (value <= hi)))


def test_estimators():
    # TI: E[Delta] linear in beta, so the trapezoid rule is exact on any ladder
    betas = jnp.asarray(ladder_power(101, 0.4))
    a = jnp.array([1.3, -2.0, 0.7])
    b = jnp.array([4.0, 0.5, -3.0])
    delta = a[:, None] + b[:, None] * betas[None, :]
    sums = delta @ estimators.trapezoid_weights(betas)
    np.testing.assert_allclose(sums, a + b / 2, rtol=1e-12)
    value, _ = estimators.ti_estimate(sums, sums + 1.0)
    np.testing.assert_allclose(value, jnp.mean(a + b / 2) + 0.5, rtol=1e-12)

    # BAR: Gaussian work obeying Crooks' theorem, log(Z1/Z0) = 1.7
    log_ratio, sd, n = 1.7, 1.5, 10_000

    def draws(key):
        kf, kr = jax.random.split(key)
        forward = log_ratio - sd**2 / 2 + sd * jax.random.normal(kf, (n,))
        reverse = -log_ratio - sd**2 / 2 + sd * jax.random.normal(kr, (n,))
        return forward, reverse

    forward, reverse = draws(jax.random.key(0))
    within(estimators.bar_estimate(forward, reverse), log_ratio)
    # the asymptotic error matches the scatter over replicates (200 of them:
    # the sd of a sample sd is about 5%, so [0.8, 1.25] is a 4-sigma band)
    values, errors = jax.vmap(lambda k: estimators.bar_estimate(*draws(k))[:2])(
        jax.random.split(jax.random.key(1), 200)
    )
    ratio = float(jnp.std(values, ddof=1) / jnp.mean(errors))
    assert 0.8 < ratio < 1.25, ratio

    # one chain per direction: no error estimate rather than a zero one
    one = jnp.array([0.3])
    assert np.isnan(float(estimators.bar_estimate(one, -one)[1]))
    assert np.isnan(float(estimators.ais_estimate(one, jax.random.key(0))[1]))


@pytest.mark.slow
def test_kernel_invariance():
    # 10-D Gaussian pi_beta at beta = 0.5, chains started from exact draws.
    # Settings deliberately off: imm twice the variance, a long trajectory.
    y = data(10)
    beta = 0.5
    mean, var = conjugate_posterior(y, beta)
    compiled = compile_model(gaussian_model, (y,))
    num_chains, num_rungs = 4096, 30
    m = num_chains // 2
    x0 = mean + jnp.sqrt(var) * jax.random.normal(jax.random.key(0), (num_chains, 10))
    pilots = jnp.array([0.0, 1.0])
    tuning = Tuning(
        betas=pilots,
        step_size=jnp.full(2, 0.4 * jnp.sqrt(var)),
        inverse_mass_matrix=jnp.full((2, 10), 2.0 * var),
        trajectory_length=jnp.full(2, 3.0 * jnp.sqrt(var)),
        positions_beta0=x0[:m],
        positions_beta1=x0[m:],
        num_gradients=jnp.zeros(()),
    )
    state = run_sweep(compiled, jnp.full(num_rungs, beta), tuning, jax.random.key(1))
    x = state.position
    assert float(jnp.mean(state.acceptance)) > 0.5
    mcse_mean = jnp.sqrt(var / num_chains)
    mcse_var = var * jnp.sqrt(2.0 / num_chains)
    assert bool(jnp.all(jnp.abs(x.mean(0) - mean) < 4 * mcse_mean))
    assert bool(jnp.all(jnp.abs(x.var(0) - var) < 4 * mcse_var))


CASE5_DIM = 20


def case5(**kwargs):
    y = data(CASE5_DIM)
    _, _, log_Z = analytic(y)
    sampler = ThermodynamicIntegration(gaussian_model, **kwargs)
    return sampler, y, float(log_Z)


@pytest.mark.slow
def test_log_evidence_gaussian():
    sampler, y, log_Z = case5(num_chains=64, ladder=2000)
    result = sampler.run(jax.random.key(0), y)
    for name in ("ti", "ais", "bar"):
        within(result.estimates[name], log_Z)
    assert all(len(e) == 2 for e in result.estimates.values()) and len(result.gap) == 2
    assert float(result.log_Z) == float(result.estimates["ti"][0])
    assert result.delta_mean.shape == (2, 2000)
    assert result.ti_sums.shape == (2, 32)
    assert result.trace is None


def groups_error_by_hand(betas, delta, num_groups=10):
    """The paper's error for one direction, written out in numpy."""
    betas, delta = np.asarray(betas), np.asarray(delta)
    gaps = np.diff(betas)
    w = 0.5 * (np.append(gaps, 0.0) + np.insert(gaps, 0, 0.0))
    sd = np.concatenate(
        [
            np.full(len(g), np.std(g, ddof=1))
            for g in np.array_split(delta, min(num_groups, delta.size))
        ]
    )
    return np.sqrt(np.sum(w**2 * sd**2))


def test_groups_error_known_answer():
    # spec 2026-12-11-ti-paper-error-one-chain, criterion 1: 40 rungs in 10
    # groups of 4; group g is offset_g + a_g * (-1, 1, -1, 1), whose sd (ddof 1)
    # is a_g * sqrt(4/3)
    betas = np.asarray(ladder_power(40, 0.4))
    gaps = np.diff(betas)
    w = 0.5 * (np.append(gaps, 0.0) + np.insert(gaps, 0, 0.0))
    pattern = np.array([-1.0, 1.0, -1.0, 1.0])
    delta, expected = [], []
    for a, offset in ((np.arange(1.0, 11.0), 5.0), (np.linspace(0.1, 3.0, 10), -2.0)):
        delta.append(
            np.concatenate([offset * g + a_g * pattern for g, a_g in enumerate(a)])
        )
        sd = np.repeat(a * np.sqrt(4.0 / 3.0), 4)
        expected.append(np.sqrt(np.sum(w**2 * sd**2)))
    got = estimators.groups_error(jnp.asarray(betas), jnp.asarray(np.stack(delta)))
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12)
    # rungs that do not divide into 10 groups: np.array_split's group sizes
    betas = np.asarray(ladder_power(43, 0.4))
    delta = np.sin(np.arange(2 * 43.0) ** 1.5).reshape(2, 43)
    got = estimators.groups_error(jnp.asarray(betas), jnp.asarray(delta))
    expected = [groups_error_by_hand(betas, d) for d in delta]
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12)


def test_one_chain_per_direction():
    # spec 2026-12-11-ti-paper-error-one-chain, criterion 2: one chain per
    # direction reports the paper's error from 10 groups of rungs, and no trace
    # unless asked for
    sampler, y, _ = case5(num_chains=2, ladder=200, pilot_num_warmup=60)
    result = sampler.run(jax.random.key(0), y)
    value, error = result.estimates["ti"]
    assert np.isfinite(float(value)) and np.isfinite(float(error)) and float(error) > 0
    assert result.ti_error_method == "groups"
    by_hand = [groups_error_by_hand(result.betas, d) for d in result.delta_mean]
    np.testing.assert_allclose(
        float(error), 0.5 * np.sqrt(np.sum(np.square(by_hand))), rtol=1e-12
    )
    assert float(result.log_Z_err) == float(error)
    np.testing.assert_allclose(float(result.gap[1]), 2 * float(error), rtol=1e-12)
    assert result.trace is None


def test_few_chains_use_chains():
    # spec 2026-12-11-ti-paper-error-one-chain, criterion 3: two chains per
    # direction keep the spread over chains
    result = ThermodynamicIntegration(gaussian_model, **SMALL).run(
        jax.random.key(0), data(2)
    )
    assert result.ti_error_method == "chains"
    up, down = np.asarray(result.ti_sums)
    expected = 0.5 * np.sqrt(np.var(up, ddof=1) / 2 + np.var(down, ddof=1) / 2)
    np.testing.assert_allclose(float(result.estimates["ti"][1]), expected, rtol=1e-12)


def test_ti_error_formula():
    # 2: two chains per direction: half the root sum of the variances of the
    # mean (ddof 1)
    result = ThermodynamicIntegration(gaussian_model, **SMALL).run(
        jax.random.key(0), data(2)
    )
    up, down = np.asarray(result.ti_sums)
    expected = 0.5 * np.sqrt(np.var(up, ddof=1) / 2 + np.var(down, ddof=1) / 2)
    _, error = result.estimates["ti"]
    np.testing.assert_allclose(float(error), expected, rtol=1e-12)


def test_removed_error_options():
    # 3
    for option in (dict(ti_error="chains"), dict(num_groups=10)):
        with pytest.raises(TypeError):
            ThermodynamicIntegration(gaussian_model, **SMALL, **option)


@pytest.mark.slow
def test_lag_brackets():
    sampler, y, log_Z = case5(num_chains=64, ladder=30, adapt=False)
    result = sampler.run(jax.random.key(0), y)
    up, down = (float(s) for s in result.ti_sums.mean(1))
    assert up < log_Z < down, (up, log_Z, down)
    gap, gap_error = result.gap
    assert float(gap) > 4 * float(gap_error)


@pytest.mark.benchmark
def test_error_calibration():
    sampler, y, log_Z = case5(num_chains=64, ladder=500, adapt=False)
    z = []
    for seed in range(32):
        value, error = sampler.run(jax.random.key(seed), y).estimates["ti"]
        z.append((float(value) - log_Z) / float(error))
    print(f"sd of z over 32 seeds: {np.std(z, ddof=1):.3f}; mean z {np.mean(z):.3f}")
    assert 0.7 <= np.std(z, ddof=1) <= 1.4, z


@pytest.mark.benchmark
def test_groups_error_calibration():
    # spec 2026-12-11-ti-paper-error-one-chain, criterion 4: one chain per
    # direction on the toy model switch, 20000 linear rungs, tuning fixed from
    # seed 1 (as benchmarks/ti_paper_rungs.py), sweeps from seeds 32-63. The
    # matching run measured 0.74; with 32 seeds the 95% interval is about +-0.2.
    init = compile_model(toy_model_a).sample_prior(jax.random.key(0), 1)
    sampler = ThermodynamicIntegration(
        toy_model_b, toy_model_a, num_chains=2, ladder=ladder_linear(20_000)
    )
    tune_key, _ = jax.random.split(jax.random.key(1))
    tuning = sampler.tune(tune_key, init=init)
    values, errors = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # one chain: low acceptance
        for seed in range(32, 64):
            key = jax.random.fold_in(jax.random.split(jax.random.key(seed))[1], 2)
            result = sampler.run(key, tuning=tuning)
            assert result.ti_error_method == "groups"
            values.append(float(result.estimates["ti"][0]))
            errors.append(float(result.estimates["ti"][1]))
    ratio = np.std(values, ddof=1) / np.sqrt(np.mean(np.square(errors)))
    print(f"groups: sd of ti over 32 seeds / RMS error = {ratio:.3f}")
    assert 0.6 <= ratio <= 1.5, ratio


@pytest.mark.benchmark
def test_error_calibration_adaptive():
    # 5 (devnotes/specs/2026-11-27-ti-one-error.md): the adaptive default,
    # 8 chains per direction, re-tuned per seed. Lower bound 0.6: the matching
    # run measured a ratio of 0.73 [0.50, 0.95] (an error slightly too large).
    sampler, y, log_Z = case5(num_chains=16, ladder=20_000)
    z = []
    for seed in range(32):
        value, error = sampler.run(jax.random.key(seed), y).estimates["ti"]
        z.append((float(value) - log_Z) / float(error))
    print(
        f"adaptive: sd of z over 32 seeds {np.std(z, ddof=1):.3f}; mean z "
        f"{np.mean(z):.3f}"
    )
    assert 0.6 <= np.std(z, ddof=1) <= 1.4, z


@pytest.mark.slow
def test_bayes_factor_same_sites():
    y = data(5)
    log_bf = path_log_evidence(y, 1.0) - path_log_evidence(y, NOISE_REF)
    # exact draws of the reference posterior (unconstrained = constrained here)
    mean, var = conjugate_posterior(y, 1.0, noise=NOISE_REF)
    init = {"mu": mean + jnp.sqrt(var) * jax.random.normal(jax.random.key(5), (32, 5))}
    sampler = ThermodynamicIntegration(
        path_model, path_reference, num_chains=64, ladder=2000
    )
    result = sampler.run(jax.random.key(0), y, init=init)
    for name in ("ti", "ais", "bar"):
        within(result.estimates[name], log_bf)


def union_model(y, x):
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
    s = numpyro.sample("s", dist.Normal(0.0, 1.0))
    numpyro.sample("y", dist.Normal(mu + s * x, 1.0), obs=y)


def union_reference(y, x):
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
    numpyro.sample("y", dist.Normal(mu, 1.0), obs=y)


@pytest.mark.slow
def test_bayes_factor_union():
    n = 30
    x = jnp.linspace(-1.0, 1.0, n)
    y = 0.3 + 0.8 * x + jax.random.normal(jax.random.key(0), (n,))

    def log_marginal(cov):
        return float(dist.MultivariateNormal(jnp.zeros(n), cov).log_prob(y))

    base = jnp.eye(n) + 4.0 * jnp.ones((n, n))
    log_bf = log_marginal(base + jnp.outer(x, x)) - log_marginal(base)
    # reference posterior draws of mu only; s is drawn from the model's prior
    precision = 1.0 / 4.0 + n
    mean = y.sum() / precision
    init = {
        "mu": mean + jax.random.normal(jax.random.key(1), (32,)) / jnp.sqrt(precision)
    }
    sampler = ThermodynamicIntegration(
        union_model, union_reference, num_chains=64, ladder=2000
    )
    result = sampler.run(jax.random.key(2), y, x, init=init)
    for name in ("ti", "ais", "bar"):
        within(result.estimates[name], log_bf)


@pytest.mark.slow
def test_bayes_factor_union_from_prior():
    # As test_bayes_factor_union, with no init: the first pilot starts from the
    # reference's prior (devnotes/specs/2026-11-30-ti-path-prior-start.md).
    n = 30
    x = jnp.linspace(-1.0, 1.0, n)
    y = 0.3 + 0.8 * x + jax.random.normal(jax.random.key(0), (n,))

    def log_marginal(cov):
        return float(dist.MultivariateNormal(jnp.zeros(n), cov).log_prob(y))

    base = jnp.eye(n) + 4.0 * jnp.ones((n, n))
    log_bf = log_marginal(base + jnp.outer(x, x)) - log_marginal(base)
    sampler = ThermodynamicIntegration(
        union_model, union_reference, num_chains=64, ladder=2000
    )
    result = sampler.run(jax.random.key(2), y, x)
    for name in ("ti", "ais", "bar"):
        within(result.estimates[name], log_bf)


def union_pair_data():
    n = 30
    x = jnp.linspace(-1.0, 1.0, n)
    return 0.3 + 0.8 * x + jax.random.normal(jax.random.key(0), (n,)), x


def test_path_prior_start():
    y, x = union_pair_data()
    sampler = ThermodynamicIntegration(
        union_model, union_reference, num_chains=8, ladder=10, pilot_num_warmup=50
    )
    tuning = sampler.tune(jax.random.key(0), y, x)
    for positions in (tuning.positions_beta0, tuning.positions_beta1):
        assert positions.shape == (4, 2)
        assert bool(jnp.all(jnp.isfinite(positions)))
    again = sampler.tune(jax.random.key(0), y, x, init="prior")
    for a, b in zip(jax.tree.leaves(tuning), jax.tree.leaves(again), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_path_prior_improper():
    y, x = union_pair_data()

    def improper_reference(y, x):
        mu = numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ()))
        numpyro.sample("y", dist.Normal(mu, 1.0), obs=y)

    def improper_model(y, x):
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        s = numpyro.sample("s", dist.ImproperUniform(dist.constraints.real, (), ()))
        numpyro.sample("y", dist.Normal(mu + s * x, 1.0), obs=y)

    kwargs = dict(num_chains=8, ladder=10, pilot_num_warmup=50)
    with pytest.raises(ValueError, match="'mu' has an improper prior"):
        ThermodynamicIntegration(union_model, improper_reference, **kwargs).tune(
            jax.random.key(0), y, x
        )
    with pytest.raises(ValueError, match=r"\['s'\].*improper prior"):
        ThermodynamicIntegration(improper_model, union_reference, **kwargs).tune(
            jax.random.key(0), y, x
        )


TOY_X, TOY_Y, TOY_N, TOY_NOISE = 204.90012, 1186.06538, 100, 1.0


def toy_model_a():
    s1 = numpyro.sample("s1", dist.Uniform(0.0, 100.0))
    numpyro.sample("s2", dist.Uniform(0.0, 100.0))  # prior only: same sites as B
    v = TOY_NOISE**2 + s1
    numpyro.factor("lik", -TOY_N * jnp.log(2 * jnp.pi * v) - 0.5 * (TOY_X + TOY_Y) / v)


def toy_model_b():
    s1 = numpyro.sample("s1", dist.Uniform(0.0, 100.0))
    s2 = numpyro.sample("s2", dist.Uniform(0.0, 100.0))
    a = TOY_NOISE**2 + s1 + s2
    b = TOY_NOISE**2 + s1 + 10 * s2
    numpyro.factor(
        "lik",
        -TOY_N / 2 * jnp.log((2 * jnp.pi) ** 2 * a * b) - 0.5 * (TOY_X / a + TOY_Y / b),
    )


def toy_log_lik_a(s1):
    v = TOY_NOISE**2 + s1
    return -TOY_N * np.log(2 * np.pi * v) - 0.5 * (TOY_X + TOY_Y) / v


def toy_log_lik_b(s1, s2):
    a, b = TOY_NOISE**2 + s1 + s2, TOY_NOISE**2 + s1 + 10 * s2
    return -TOY_N / 2 * np.log((2 * np.pi) ** 2 * a * b) - 0.5 * (TOY_X / a + TOY_Y / b)


def toy_log_bf():
    """ln(Z_B / Z_A) by quadrature (Malnati et al. eqs. 34 and 38).

    Model B's posterior mode sits on the boundary s1 = 0, so the 2-D integral is
    nested ``quad`` with breakpoints near 0 (a single ``dblquad`` under-resolved
    it by 0.089).
    """
    c = -300.0
    opts = dict(points=[1.0, 5.0, 20.0], limit=500, epsabs=0, epsrel=1e-12)

    def quad(f):
        return integrate.quad(f, 0, 100, **opts)[0]

    z_a = quad(lambda s1: np.exp(toy_log_lik_a(s1) - c)) / 100
    z_b = quad(lambda s1: quad(lambda s2: np.exp(toy_log_lik_b(s1, s2) - c))) / 1e4
    return np.log(z_b) - np.log(z_a)


def toy_log_bf_trapezoid(num_points):
    """ln(Z_B / Z_A) by the trapezoid rule in log space, on s = 100 u^3."""
    s = 100.0 * np.linspace(0.0, 1.0, num_points) ** 3
    half_widths = np.log(np.diff(s) / 2)

    def log_trapezoid(log_f):  # integrates over the last axis
        pairs = np.logaddexp(log_f[..., 1:], log_f[..., :-1])
        return logsumexp(pairs + half_widths, -1)

    log_z_a = log_trapezoid(toy_log_lik_a(s)) - np.log(100)
    inner = log_trapezoid(toy_log_lik_b(s[:, None], s[None, :]))
    return log_trapezoid(inner) - np.log(1e4) - log_z_a


def test_toy_truth_converged():
    # two independent integrations of the toy model's ln BF agree to 1e-3
    quadrature = toy_log_bf()
    coarse, fine = toy_log_bf_trapezoid(1000), toy_log_bf_trapezoid(2000)
    assert abs(fine - coarse) < 1e-4, (coarse, fine)
    assert abs(quadrature - fine) < 1e-3, (quadrature, fine)


@pytest.mark.slow
def test_paper_toy_model():
    # The paper gives no noise width; with n = 1 the quadrature truth is 27.4689.
    log_bf = toy_log_bf()
    assert abs(log_bf - 27.4689) < 1e-3
    init = compile_model(toy_model_a).sample_prior(jax.random.key(0), 32)
    sampler = ThermodynamicIntegration(
        toy_model_b, toy_model_a, num_chains=64, ladder=5000
    )
    result = sampler.run(jax.random.key(1), init=init)
    within(result.estimates["ti"], log_bf)


SMALL = dict(num_chains=4, ladder=20, pilot_num_warmup=60)


def test_determinism_and_reuse(monkeypatch):
    y = data(2)
    sampler = ThermodynamicIntegration(gaussian_model, **SMALL)
    first = sampler.run(jax.random.key(0), y)
    second = sampler.run(jax.random.key(0), y)
    for a, b in (
        (first.ti_sums, second.ti_sums),
        (first.ais_log_weights, second.ais_log_weights),
        (first.delta_mean, second.delta_mean),
        (first.tuning.step_size, second.tuning.step_size),
        (first.betas, second.betas),
        (first.first_round.ti_sums, second.first_round.ti_sums),
    ):
        np.testing.assert_array_equal(a, b)
    assert float(first.log_Z) == float(second.log_Z)

    calls = []
    original = ThermodynamicIntegration.tune

    def counting_tune(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ThermodynamicIntegration, "tune", counting_tune)
    reused = sampler.run(jax.random.key(0), y, tuning=first.tuning)
    assert not calls
    assert reused.tuning is first.tuning
    assert reused.first_round.tuning is first.tuning
    np.testing.assert_array_equal(reused.ti_sums, first.ti_sums)
    np.testing.assert_array_equal(reused.betas, first.betas)
    sampler.run(jax.random.key(0), y)
    assert len(calls) == 1


def test_adaptive_default():
    # 2: an integer ladder runs a linear round of first_rungs, then a Neyman
    # round of n rungs, with keys from one split of rng_key.
    y = data(2)
    key, n = jax.random.key(3), 40
    sampler = ThermodynamicIntegration(
        gaussian_model, num_chains=4, ladder=n, first_rungs=20, pilot_num_warmup=60
    )
    assert ThermodynamicIntegration(gaussian_model, **SMALL).first_rungs == 250
    result = sampler.run(key, y)
    betas = np.asarray(result.betas)
    assert betas.shape == (n,) and betas[0] == 0.0 and betas[-1] == 1.0
    assert np.all(np.diff(betas) > 0)
    assert not np.allclose(betas, np.linspace(0.0, 1.0, n))
    first = result.first_round
    np.testing.assert_array_equal(first.betas, ladder_linear(20))
    assert first.first_round is None and first.tuning is result.tuning
    np.testing.assert_array_equal(result.betas, neyman_ladder(first, n))

    # the same as the two rounds run by hand
    tune_key, first_key, second_key = jax.random.split(key, 3)
    tuning = sampler.tune(tune_key, y)
    np.testing.assert_array_equal(tuning.step_size, result.tuning.step_size)
    by_hand = ThermodynamicIntegration(
        gaussian_model, num_chains=4, ladder=ladder_linear(20), pilot_num_warmup=60
    ).run(first_key, y, tuning=tuning)
    np.testing.assert_array_equal(by_hand.ti_sums, first.ti_sums)
    second = ThermodynamicIntegration(
        gaussian_model, num_chains=4, ladder=result.betas, pilot_num_warmup=60
    ).run(second_key, y, tuning=tuning)
    np.testing.assert_array_equal(second.ti_sums, result.ti_sums)
    # num_gradients counts tuning and both sweeps
    sweeps = (first.num_gradients - tuning.num_gradients) + (
        second.num_gradients - tuning.num_gradients
    )
    assert float(result.num_gradients) == float(tuning.num_gradients + sweeps)

    # first_rungs is clipped to n
    small = ThermodynamicIntegration(gaussian_model, **SMALL)
    clipped = small.run(key, y, tuning=tuning)
    assert clipped.first_round.betas.shape == (SMALL["ladder"],)


def test_array_ladder_not_adapted():
    # 3: an array ladder is used as given, with adapt=True or False
    y = data(2)
    ladder = ladder_power(20, 0.5)
    settings = dict(num_chains=4, ladder=ladder, pilot_num_warmup=60)
    key = jax.random.key(4)
    result = ThermodynamicIntegration(gaussian_model, **settings).run(key, y)
    np.testing.assert_array_equal(result.betas, ladder)
    assert result.first_round is None
    off = ThermodynamicIntegration(gaussian_model, adapt=False, **settings).run(
        key, y, tuning=result.tuning
    )
    np.testing.assert_array_equal(off.ti_sums, result.ti_sums)


def test_adapt_false_unchanged():
    # 4: adapt=False is one sweep on the linear ladder: tune with the first of
    # split(rng_key, 3), then the chunk API from rng_key, bit for bit
    y = data(2)
    key = jax.random.key(5)
    sampler = ThermodynamicIntegration(gaussian_model, adapt=False, **SMALL)
    result = sampler.run(key, y)
    assert result.first_round is None
    np.testing.assert_array_equal(result.betas, ladder_linear(SMALL["ladder"]))
    tuning = sampler.tune(jax.random.split(key, 3)[0], y)
    np.testing.assert_array_equal(tuning.step_size, result.tuning.step_size)
    state = sampler.init_sweep(key, y, tuning=tuning)
    state = sampler.sweep_fn(y)(state, SMALL["ladder"])
    by_hand = sampler.finish_sweep(state, y)
    for name in ("ti_sums", "ais_log_weights", "delta_mean", "num_gradients"):
        np.testing.assert_array_equal(getattr(result, name), getattr(by_hand, name))
    assert float(result.log_Z) == float(by_hand.log_Z)


@pytest.mark.slow
def test_adaptive_gaussian():
    # 6: case 5 with the default (linear 250, then Neyman 1000): ti within 4
    # errors and gap below 15 (over 16 seeds linear 1000 averaged 28.7 and
    # this setting 8.0; devnotes/experiments/2026-11-27-ti-neyman.md)
    sampler, y, log_Z = case5(num_chains=64, ladder=1000)
    result = sampler.run(jax.random.key(0), y)
    assert result.first_round.betas.shape == (250,)
    within(result.estimates["ti"], log_Z)
    assert float(result.gap[0]) < 15.0, result.gap


def test_chain_batches_match():
    # advancing chains in sequential batches computes the same transitions
    y = data(2)
    tuning = ThermodynamicIntegration(gaussian_model, **SMALL).tune(
        jax.random.key(0), y
    )
    results = [
        ThermodynamicIntegration(gaussian_model, chain_batch_size=b, **SMALL).run(
            jax.random.key(1), y, tuning=tuning
        )
        for b in (None, 2)
    ]
    np.testing.assert_allclose(results[0].ti_sums, results[1].ti_sums, rtol=1e-10)
    np.testing.assert_allclose(
        results[0].final_positions["mu"], results[1].final_positions["mu"], rtol=1e-10
    )


def test_pilot_excludes_stuck_chains():
    # The second warmup phase starts from the median step size and mean metric
    # of the chains outlier_chains does not flag; a chain stuck far below the
    # others (log density -1e6, a step size 1e-8 and a metric 1e6) must not
    # change them at all (rtol 1e-12).
    healthy_steps = jnp.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
    healthy_imms = jnp.linspace(1.0, 2.0, 14).reshape(7, 2)
    logdensity = jnp.concatenate([-jnp.linspace(10.0, 12.0, 7), jnp.array([-1e6])])
    step, imm, flagged = pilot_start(
        logdensity,
        jnp.concatenate([healthy_steps, jnp.array([1e-8])]),
        jnp.concatenate([healthy_imms, jnp.full((1, 2), 1e6)]),
    )
    assert int(flagged) == 1
    np.testing.assert_allclose(step, jnp.median(healthy_steps), rtol=1e-12)
    np.testing.assert_allclose(imm, healthy_imms.mean(0), rtol=1e-12)


def scale_model(y):
    s = numpyro.sample("s", dist.HalfNormal(1.0))
    numpyro.sample("y", dist.Normal(0.0, s), obs=y)


def test_pilot_warns_about_stuck_chains():
    # one chain started at 1e3 prior sds in log(s): its log density is not
    # finite, so it never moves and is flagged
    y = 0.7 * jax.random.normal(jax.random.key(3), (20,))
    start = 0.5 * jax.random.normal(jax.random.key(4), (4,)) - 0.3
    sampler = ThermodynamicIntegration(scale_model, **SMALL | {"num_chains": 8})
    with pytest.warns(UserWarning, match="far below the others"):
        tuning = sampler.tune(jax.random.key(0), y, init={"s": start.at[0].set(1e3)})
    assert bool(jnp.all(jnp.isfinite(tuning.step_size)))


def test_num_chains_validation():
    for num_chains in (0, 1, 3):
        with pytest.raises(ValueError, match="even"):
            ThermodynamicIntegration(gaussian_model, num_chains=num_chains, ladder=10)


class NoSampleNormal(dist.Normal):
    def sample(self, key, sample_shape=()):
        raise AssertionError("sample was called")


def no_sample_model(y):
    mu = numpyro.sample("mu", NoSampleNormal(0.0, PRIOR_SD).expand([2]).to_event(1))
    numpyro.sample("y", dist.Normal(mu, 1.0).to_event(1), obs=y)


def test_init_without_sample():
    y = data(2)
    init = {"mu": jax.random.normal(jax.random.key(0), (8, 2))}
    sampler = ThermodynamicIntegration(no_sample_model, **SMALL)
    result = sampler.run(jax.random.key(1), y, init=init)
    assert np.isfinite(float(result.log_Z))


_FLOAT32_SCRIPT = """
import jax, jax.numpy as jnp
import numpyro, numpyro.distributions as dist
from numpyro_blackjax import ThermodynamicIntegration

def model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0).expand([2]).to_event(1))
    numpyro.sample("y", dist.Normal(mu, 1.0).to_event(1), obs=y)

y = 1.0 + jax.random.normal(jax.random.key(0), (20, 2))
r = ThermodynamicIntegration(model, num_chains=4, ladder=20, pilot_num_warmup=60).run(
    jax.random.key(1), y
)
arrays = [r.betas, r.log_Z, r.log_Z_err, r.delta_mean, r.delta_var, r.ti_sums,
          r.ais_log_weights, r.gap[0], r.gap[1], r.tuning.step_size,
          r.final_positions["mu"]] + [e[0] for e in r.estimates.values()] + [
          e[1] for e in r.estimates.values()]
print(sorted({str(a.dtype) for a in arrays}))
"""


def test_float32():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="0")
    out = subprocess.run(
        [sys.executable, "-c", _FLOAT32_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().splitlines()[-1] == "['float32']"


def half_line(y):
    x = numpyro.sample("x", dist.Normal(0.0, 1.0))
    numpyro.factor("lik", jnp.where(x > 0, -0.5 * x**2, -jnp.inf))


def test_nonfinite_delta():
    sampler = ThermodynamicIntegration(half_line, **SMALL)
    with pytest.raises(ValueError, match=r"rungs? \[0"):
        sampler.run(jax.random.key(0), None)


def test_imm_interpolates_precision():
    """Pilot metrics 1 / (p0 + beta p1) are interpolated exactly: the Hessian of
    log pi_beta is affine in beta, so the sweep interpolates precisions.
    (devnotes/specs/2026-12-01-ti-metric-interpolation.md, criterion 1)"""
    p0 = jnp.array([1.0, 4.0, 0.5])
    p1 = jnp.array([271.0, 10.0, 0.0])
    betas = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    imm = 1.0 / (p0 + betas[:, None] * p1)
    base = hand_tuning()
    tuning = base._replace(betas=betas, inverse_mass_matrix=imm)
    for p, beta in enumerate(betas):
        _, got, _ = sweep.interpolate_settings(tuning, beta)
        np.testing.assert_allclose(got, imm[p], rtol=1e-12)
    for beta in (0.003, 0.01, 0.05, 0.1, 0.4, 0.6, 0.95):
        _, got, _ = sweep.interpolate_settings(tuning, beta)
        np.testing.assert_allclose(got, 1.0 / (p0 + beta * p1), rtol=1e-12)


SWITCH_NOISE, SWITCH_PRIOR_SD = 0.5, 1.0
SWITCH_X = np.linspace(-1.0, 1.0, 200)
SWITCH_Y = (
    0.3
    + 0.25 * SWITCH_X
    + SWITCH_NOISE * np.random.default_rng(0).normal(size=SWITCH_X.size)
)


def switch_full(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, SWITCH_PRIOR_SD))
    b = numpyro.sample("b", dist.Normal(0.0, SWITCH_PRIOR_SD))
    numpyro.sample("y", dist.Normal(a + b * x, SWITCH_NOISE), obs=y)


def switch_null(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, SWITCH_PRIOR_SD))
    numpyro.sample("y", dist.Normal(a, SWITCH_NOISE), obs=y)


def switch_log_bf():
    """Exact log(Z_full / Z_null): y is Gaussian with covariance
    noise^2 I + prior_sd^2 A A^T for each design matrix A."""

    def log_evidence(design):
        cov = SWITCH_NOISE**2 * np.eye(SWITCH_X.size)
        cov = cov + SWITCH_PRIOR_SD**2 * design @ design.T
        return stats.multivariate_normal(np.zeros(SWITCH_X.size), cov).logpdf(SWITCH_Y)

    ones = np.ones((SWITCH_X.size, 1))
    return log_evidence(np.hstack([ones, SWITCH_X[:, None]])) - log_evidence(ones)


@pytest.fixture(scope="module")
def switch_runs():
    """The nested regression switch, where the variance of b falls from 1 at
    beta = 0 to 0.07 at beta = 0.05 (2026-12-01-ti-metric-interpolation.md)."""
    sampler = ThermodynamicIntegration(
        switch_full, reference=switch_null, num_chains=64, ladder=2000, store_trace=True
    )
    return [sampler.run(jax.random.key(seed), SWITCH_X, SWITCH_Y) for seed in range(4)]


@pytest.mark.slow
def test_regression_switch_acceptance(switch_runs):
    for result in switch_runs:
        per_rung = np.asarray(result.trace["acceptance"]).mean(axis=1)
        assert per_rung.min() >= 0.3, per_rung.min()


@pytest.mark.slow
def test_regression_switch_log_bf(switch_runs):
    truth = switch_log_bf()
    for result in switch_runs:
        within(result.estimates["ti"], truth)
        assert float(result.estimates["ti"][1]) < 0.1, result.estimates["ti"]


def wide_step_tuning(sampler, y):
    """The sampler's own tuning with step sizes 10 times too long, so almost no
    proposal is accepted (devnotes/specs/2026-12-01-ti-acceptance-warning.md)."""
    tuning = sampler.tune(jax.random.key(0), y)
    return tuning._replace(step_size=10.0 * tuning.step_size)


def test_acceptance_warning():
    y = data(2)
    sampler = ThermodynamicIntegration(
        gaussian_model, num_chains=16, ladder=50, adapt=False
    )
    tuning = wide_step_tuning(sampler, y)
    with pytest.warns(RuntimeWarning, match="acceptance") as record:
        sampler.run(jax.random.key(1), y, tuning=tuning)
    message = str(record[0].message)
    assert "beta" in message and "8 chains per direction" in message, message


def test_acceptance_warning_chunks():
    y = data(2)
    sampler = ThermodynamicIntegration(
        gaussian_model, num_chains=16, ladder=50, adapt=False
    )
    tuning = wide_step_tuning(sampler, y)
    state = sampler.init_sweep(jax.random.key(1), y, tuning=tuning)
    state = sampler.sweep_fn(y)(state, 50)
    with pytest.warns(RuntimeWarning, match="acceptance"):
        sampler.finish_sweep(state, y)


@pytest.mark.slow
def test_regression_switch_no_warning():
    sampler = ThermodynamicIntegration(
        switch_full, reference=switch_null, num_chains=64, ladder=2000
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for seed in range(4):
            sampler.run(jax.random.key(seed), SWITCH_X, SWITCH_Y)
    messages = [str(w.message) for w in record if "acceptance" in str(w.message)]
    assert not messages, messages
