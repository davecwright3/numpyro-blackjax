"""Adaptive ladders and rounds.

Spec: devnotes/specs/2026-11-27-ti-adaptive-ladder-and-resume.md.

Tiers as in test_ti.py: unmarked tests are fast, ``benchmark`` runs only with
``-m benchmark``.
"""

import itertools
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_tempered_gaussian import analytic, data, gaussian_model

from numpyro_blackjax import (
    SweepState,
    ThermodynamicIntegration,
    ladder_linear,
    neyman_ladder,
)
from numpyro_blackjax.results import TIResult


def synthetic_result(betas, sigma, chains_per_direction):
    """A TIResult whose per-rung spread of Delta is ``sigma``.

    With several chains, Delta has mean 0 and variance sigma^2 over chains at
    every rung. With one chain per direction, the two directions sit at
    +sigma and -sigma, which pools to the same spread.
    """
    betas = jnp.asarray(betas)
    n, m = betas.shape[0], chains_per_direction
    sigma = jnp.broadcast_to(jnp.asarray(sigma, betas.dtype), (n,))
    if m == 1:
        mean = jnp.stack([sigma, -sigma])
        var = jnp.zeros((2, n))
    else:
        mean = jnp.zeros((2, n))
        var = jnp.stack([sigma**2, sigma**2])
    fields = dict.fromkeys(TIResult.__dataclass_fields__)
    fields |= dict(
        betas=betas,
        delta_mean=mean,
        delta_var=var,
        ti_sums=jnp.zeros((2, m)),
        ais_log_weights=jnp.zeros((2, m)),
    )
    return TIResult(**fields)


def density_ratio(ladder, low, high):
    """Median rung density (1 / gap) on ``low`` over that on ``high``."""
    ladder = np.asarray(ladder)
    mid = 0.5 * (ladder[1:] + ladder[:-1])
    density = 1.0 / np.diff(ladder)

    def on(interval):
        return np.median(density[(mid > interval[0]) & (mid < interval[1])])

    return on(low) / on(high)


def check_ladder_shape(ladder, num_rungs):
    ladder = np.asarray(ladder)
    assert ladder.shape == (num_rungs,)
    assert ladder[0] == 0.0 and ladder[-1] == 1.0
    assert np.all(np.diff(ladder) > 0)


def step_sigma(betas):
    return jnp.where(jnp.asarray(betas) < 0.2, 4.0, 1.0)


# ---- 1 ----------------------------------------------------------------------


def test_neyman_density():
    # sigma = 4 below beta = 0.2 (a group boundary with 10 groups on a linear
    # ladder) and 1 above: the new rungs are 4 times denser below 0.2 (+-10%).
    betas = ladder_linear(1000)
    for m in (4, 1):  # several chains per direction, and the paper's one
        result = synthetic_result(betas, step_sigma(betas), m)
        ladder = neyman_ladder(result, 3001)
        check_ladder_shape(ladder, 3001)
        ratio = density_ratio(ladder, (0.0, 0.2), (0.2, 1.0))
        assert abs(ratio / 4.0 - 1.0) < 0.1, (m, ratio)


# ---- 1b ---------------------------------------------------------------------


def test_smoothed():
    betas = ladder_linear(1000)
    result = synthetic_result(betas, step_sigma(betas), 4)
    ladder = neyman_ladder(result, 3001, method="smoothed")
    check_ladder_shape(ladder, 3001)
    # away from the step, which the moving window blurs over about 0.01 in beta
    ratio = density_ratio(ladder, (0.02, 0.18), (0.3, 1.0))
    assert abs(ratio / 4.0 - 1.0) < 0.1, ratio
    with pytest.raises(ValueError, match="groups"):
        neyman_ladder(synthetic_result(betas, 1.0, 1), 100, method="smoothed")
    with pytest.raises(ValueError, match="method"):
        neyman_ladder(result, 100, method="other")


# ---- 2 ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["groups", "smoothed"])
def test_floor(method):
    # sigma = 0 on beta < 0.5: that half keeps at least floor x the mean rung
    # density. The floor is met exactly in the limit; 2% slack covers the
    # rounding of rungs to quantiles.
    betas = ladder_linear(1000)
    result = synthetic_result(betas, jnp.where(betas < 0.5, 0.0, 1.0), 4)
    num_rungs, floor = 2001, 0.1
    ladder = np.asarray(neyman_ladder(result, num_rungs, method=method, floor=floor))
    check_ladder_shape(ladder, num_rungs)
    mean_density = num_rungs - 1  # gaps per unit beta
    in_half = np.sum(np.diff(ladder)[ladder[1:] <= 0.45])
    gaps_in_half = np.sum(ladder[1:] <= 0.45)
    assert gaps_in_half / in_half >= floor * mean_density * 0.98


# ---- 3 ----------------------------------------------------------------------


@pytest.mark.benchmark
def test_neyman_not_worse():
    y = data(20)
    _, _, log_Z = analytic(y)
    sampler = ThermodynamicIntegration(
        gaussian_model, num_chains=64, ladder=2000, adapt=False
    )
    tuning = sampler.tune(jax.random.key(100), y)
    pilot = sampler.run(jax.random.key(101), y, tuning=tuning)
    neyman = ThermodynamicIntegration(
        gaussian_model, num_chains=64, ladder=neyman_ladder(pilot, 2000)
    )
    linear, adapted = [], []
    for seed in range(16):
        key = jax.random.key(seed)
        linear.append(float(sampler.run(key, y, tuning=tuning).log_Z))
        adapted.append(float(neyman.run(key, y, tuning=tuning).log_Z))
    print(
        f"sd linear {np.std(linear, ddof=1):.3f}, sd Neyman "
        f"{np.std(adapted, ddof=1):.3f}; mean errors "
        f"{np.mean(linear) - float(log_Z):.3f}, {np.mean(adapted) - float(log_Z):.3f}"
    )
    assert np.std(adapted, ddof=1) <= np.std(linear, ddof=1)


# ---- 4 ----------------------------------------------------------------------


def test_run_rounds(monkeypatch):
    y = data(2)
    sampler = ThermodynamicIntegration(
        gaussian_model, num_chains=4, ladder=20, pilot_num_warmup=60
    )
    calls = []
    original = ThermodynamicIntegration.tune

    def counting_tune(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ThermodynamicIntegration, "tune", counting_tune)
    rounds = (40, 60)
    results = sampler.run_rounds(jax.random.key(0), y, rounds=rounds)
    assert len(calls) == 1
    # round 1 runs on the sampler's own ladder; rounds sizes the later ones
    assert [r.betas.shape[0] for r in results] == [20, 40, 60]
    np.testing.assert_array_equal(results[0].betas, sampler.betas)
    for previous, result in itertools.pairwise(results):
        np.testing.assert_array_equal(
            result.betas, neyman_ladder(previous, result.betas.shape[0])
        )
        assert result.tuning is results[0].tuning
    assert all(np.isfinite(float(r.log_Z)) for r in results)


def test_groups_clipped():
    # More groups than old rungs: one group per rung, the same ladder as
    # num_groups equal to the number of rungs.
    betas = ladder_linear(5)
    result = synthetic_result(betas, jnp.arange(1.0, 6.0), 4)
    np.testing.assert_array_equal(
        neyman_ladder(result, 50), neyman_ladder(result, 50, num_groups=5)
    )


@pytest.mark.parametrize("name", ["init_sweep", "finish_sweep", "run_rounds"])
def test_module_functions_removed(name):
    # The chunk and rounds API are methods of the sampler only.
    import numpyro_blackjax
    import numpyro_blackjax.ti

    assert callable(getattr(ThermodynamicIntegration, name))
    for module in (numpyro_blackjax, numpyro_blackjax.ti):
        assert not hasattr(module, name)
        with pytest.raises(ImportError):
            exec(f"from {module.__name__} import {name}")


# ---- 5 ----------------------------------------------------------------------


def results_equal(a, b):
    for name in (
        "ti_sums",
        "ais_log_weights",
        "delta_mean",
        "delta_var",
        "acceptance_rate",
        "num_divergent",
        "num_gradients",
        "betas",
    ):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), name)
    np.testing.assert_array_equal(a.final_positions["mu"], b.final_positions["mu"])
    for key in a.estimates:
        assert float(a.estimates[key][0]) == float(b.estimates[key][0]), key
        assert float(a.estimates[key][1]) == float(b.estimates[key][1]), key
    np.testing.assert_array_equal(a.trace["delta"], b.trace["delta"])


def chunk_sampler(num_rungs=20):
    return ThermodynamicIntegration(
        gaussian_model,
        num_chains=4,
        ladder=num_rungs,
        pilot_num_warmup=60,
        store_trace=True,
        adapt=False,
    )


def test_chunks_identical():
    y = data(2)
    num_rungs = 20
    sampler = chunk_sampler(num_rungs)
    tuning = sampler.tune(jax.random.key(0), y)
    key = jax.random.key(1)
    whole = sampler.run(key, y, tuning=tuning)

    step = sampler.sweep_fn(y)
    for chunk in (1, 7, num_rungs):
        state = sampler.init_sweep(key, y, tuning=tuning)
        while int(state.step) < num_rungs:
            state = step(state, chunk)
        state = step(state, chunk)  # past the end: no change
        assert int(state.step) == num_rungs
        results_equal(sampler.finish_sweep(state, y), whole)

    # a state pickled mid-sweep resumes to the same result, with a new step
    state = step(sampler.init_sweep(key, y, tuning=tuning), 7)
    restored = pickle.loads(pickle.dumps(state))
    assert isinstance(restored, SweepState)
    np.testing.assert_array_equal(restored.betas, sampler.betas)
    np.testing.assert_array_equal(restored.tuning.step_size, tuning.step_size)
    restored = sampler.sweep_fn(y)(restored, num_rungs)
    results_equal(sampler.finish_sweep(restored, y), whole)

    unfinished = sampler.init_sweep(key, y, tuning=tuning)
    with pytest.raises(ValueError, match="step"):
        sampler.finish_sweep(unfinished, y)


def test_step_compiles_once(monkeypatch):
    # sweep_fn compiles the model once; calls with different num_steps reuse
    # both the model and the jitted program (a counter in the model's Python
    # body would also count jit traces of the program).
    y = data(2)
    sampler = chunk_sampler()
    tuning = sampler.tune(jax.random.key(0), y)
    compiles, traces = [], []
    original = ThermodynamicIntegration._compile

    def counting_compile(self, *args, **kwargs):
        compiles.append(1)
        return original(self, *args, **kwargs)

    def counting_model(y):
        traces.append(1)
        gaussian_model(y)

    monkeypatch.setattr(ThermodynamicIntegration, "_compile", counting_compile)
    counted = ThermodynamicIntegration(
        counting_model, num_chains=4, ladder=20, pilot_num_warmup=60
    )
    step = counted.sweep_fn(y)
    assert len(compiles) == 1
    state = counted.init_sweep(jax.random.key(1), y, tuning=tuning)
    state = step(state, 3)
    traces_after_first = len(traces)
    for num_steps in (1, 5, 2, 9):
        state = step(state, num_steps)
    assert int(state.step) == 20
    assert len(compiles) == 2  # sweep_fn, and init_sweep checking the tuning
    assert len(traces) == traces_after_first  # no retrace for new num_steps
    assert not hasattr(counted, "_program_cache")
