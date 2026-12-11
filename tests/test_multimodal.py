"""Phase 4: tempered SMC on Gaussian mixtures with analytic answers.

Numbers behind the defaults are from ``benchmarks/``; see the plan's Phase 4
status. These tests keep the cheap 2-D cases as regressions.
"""

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from mixtures import Mixture

from numpyro_blackjax import (
    IndependenceProposal,
    TemperedSMC,
    gmm_move,
    hmc_mutation,
)

NUM_RUNS = 12
NUM_PARTICLES = 1000


def errors(mixture, result, site="x"):
    x = np.asarray(result.particles[site])
    fractions = np.asarray(mixture.mode_fractions(x))[:, 0]
    return fractions - mixture.posterior_weights[0], np.asarray(
        result.log_Z
    ) - mixture.log_Z


def mean_within(err, k=4.0, floor=0.0):
    se = err.std(ddof=1) / np.sqrt(len(err))
    return abs(err.mean()) < k * se + floor


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(posterior_weights=[0.8, 0.2]),
        dict(posterior_weights=[0.5, 0.5], sigmas=[0.2, 0.6]),
    ],
    ids=["80/20", "widths"],
)
@pytest.mark.slow
def test_global_move_gives_iid_mode_weights(kwargs):
    mixture = Mixture.make(2, **kwargs)
    result = TemperedSMC(
        mixture.model, num_particles=NUM_PARTICLES, num_independent_runs=NUM_RUNS
    ).run(jax.random.key(0))
    # "auto" turned the global move on
    assert not np.isnan(result.history.global_acceptance_rate[0, 0])
    w_err, lz_err = errors(mixture, result)
    w = mixture.posterior_weights[0]
    iid = np.sqrt(w * (1 - w) / NUM_PARTICLES)
    assert np.sqrt(np.mean(w_err**2)) < 1.6 * iid
    assert mean_within(w_err, floor=0.005)
    assert mean_within(lz_err, floor=0.01)


def test_without_global_move_mode_weights_scatter_more():
    """Documents the problem the global move solves: unequal widths."""
    mixture = Mixture.make(2, [0.5, 0.5], sigmas=[0.2, 0.6])
    w_err, lz_err = errors(
        mixture,
        TemperedSMC(
            mixture.model,
            num_particles=NUM_PARTICLES,
            num_independent_runs=NUM_RUNS,
            mutation=hmc_mutation(global_move=None),
        ).run(jax.random.key(0)),
    )
    iid = np.sqrt(0.25 / NUM_PARTICLES)
    assert np.sqrt(np.mean(w_err**2)) > 2.5 * iid
    assert mean_within(lz_err, floor=0.02)  # still unbiased, just noisier


@pytest.mark.slow
def test_global_move_restricted_to_one_site():
    """Bimodal site ``a``, unimodal ``b``; the move only proposes ``a``."""
    mixture = Mixture.make(2, [0.8, 0.2], sigmas=[0.2, 0.4])

    def model():
        a = numpyro.sample(
            "a", dist.Normal(0.0, mixture.prior_sd).expand([2]).to_event(1)
        )
        numpyro.factor("lik_a", mixture.loglikelihood(a))
        b = numpyro.sample("b", dist.Normal(0.0, 1.0).expand([3]).to_event(1))
        numpyro.sample(
            "y", dist.Normal(b, 0.5).to_event(1), obs=np.array([1.0, -1.0, 0.5])
        )

    result = TemperedSMC(
        model,
        num_particles=NUM_PARTICLES,
        num_independent_runs=NUM_RUNS,
        mutation=hmc_mutation(global_move=gmm_move(sites=["a"])),
    ).run(jax.random.key(1))
    w_err, _ = errors(mixture, result, site="a")
    iid = np.sqrt(0.16 / NUM_PARTICLES)
    assert np.sqrt(np.mean(w_err**2)) < 1.6 * iid
    b = np.asarray(result.particles["b"]).reshape(-1, 3)
    post_var = 1.0 / (1.0 + 4.0)
    np.testing.assert_allclose(
        b.mean(0), 4.0 * post_var * np.array([1.0, -1.0, 0.5]), atol=0.02
    )
    np.testing.assert_allclose(b.var(0), post_var, rtol=0.05)


def narrow_mode_proposal(mixture, scale=2.0):
    """A Gaussian around the narrow mode (mode 0), ``scale`` times its width."""
    import jax.numpy as jnp

    mean = jnp.asarray(mixture.posterior_means[0])
    sd = scale * float(mixture.posterior_sds[0])
    return IndependenceProposal(
        sample=lambda key: {
            "x": mean + sd * jax.random.normal(key, mean.shape, mean.dtype)
        },
        log_prob=lambda p: jnp.sum(dist.Normal(mean, sd).log_prob(p["x"])),
    )


@pytest.mark.slow
def test_user_proposal_finds_a_mode_no_particle_reaches():
    """10-D, equal weights, widths 0.2 vs 0.6: without help every run loses the
    narrow mode (log Z off by log 2). A user proposal near it brings it back."""
    mixture = Mixture.make(10, [0.5, 0.5], sigmas=[0.2, 0.6])
    move = gmm_move(proposal=narrow_mode_proposal(mixture), proposal_weight=0.5)
    result = TemperedSMC(
        mixture.model,
        num_particles=NUM_PARTICLES,
        num_independent_runs=NUM_RUNS,
        mutation=hmc_mutation(global_move=move),
    ).run(jax.random.key(2))
    w_err, lz_err = errors(mixture, result)
    assert abs(w_err.mean()) < 0.05, w_err
    assert abs(lz_err.mean()) < 0.1, lz_err


def test_user_proposal_alone_and_validation():
    mixture = Mixture.make(2, [0.8, 0.2], sigmas=[0.2, 0.4])
    move = gmm_move(
        proposal=narrow_mode_proposal(mixture, scale=20.0), proposal_weight=1.0
    )
    result = TemperedSMC(
        mixture.model,
        num_particles=NUM_PARTICLES,
        num_independent_runs=4,
        mutation=hmc_mutation(global_move=move),
    ).run(jax.random.key(3))
    w_err, lz_err = errors(mixture, result)
    assert np.all(np.abs(w_err) < 0.06), w_err
    assert np.all(np.abs(lz_err) < 0.1), lz_err
    with pytest.raises(ValueError, match="proposal_weight"):
        gmm_move(proposal=narrow_mode_proposal(mixture), proposal_weight=0.0)


def test_auto_global_move_off_in_high_dimension():
    from numpyro_blackjax.kernels import (
        AUTO_GLOBAL_MOVE_MAX_DIM,
        resolve_global_move,
    )

    assert resolve_global_move("auto", AUTO_GLOBAL_MOVE_MAX_DIM) is not None
    assert resolve_global_move("auto", AUTO_GLOBAL_MOVE_MAX_DIM + 1) is None
    with pytest.raises(ValueError, match="global_move"):
        hmc_mutation(global_move="always")


@pytest.mark.parametrize(
    "shortcut", [{"metric": "dense"}, {"num_mcmc_steps": 3}, {"global_move": None}]
)
def test_move_is_configured_only_through_mutation(shortcut):
    with pytest.raises(TypeError):
        TemperedSMC(lambda: None, **shortcut)
