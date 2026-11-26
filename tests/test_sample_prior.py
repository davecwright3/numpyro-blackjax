"""CompiledModel.sample_prior: exact independent prior draws, memory bounded by
the chunk size, likelihood factors not evaluated."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from scipy import stats

from numpyro_blackjax_samplers import compile_model
from numpyro_blackjax_samplers import model as model_module

# One likelihood evaluation needs an array this size (200 x 500 f64 = 800 kB).
HEAVY = jnp.ones((200, 500))


def heavy_model(x):
    a = numpyro.sample("a", dist.Normal(0.0, 1.0))
    s = numpyro.sample("s", dist.HalfNormal(1.0))
    numpyro.factor("ll", -0.5 * jnp.sum((x * a) ** 2) / s)


def mixed_model():
    numpyro.sample("mu", dist.Normal(1.0, 2.0))
    numpyro.sample("sigma", dist.HalfNormal(3.0))
    numpyro.sample("u", dist.Uniform(-1.0, 4.0).expand([2]).to_event(1))
    numpyro.factor("ll", 0.0)


def _temp_bytes(compiled, num_samples):
    lowered = jax.jit(lambda key: compiled.sample_prior(key, num_samples)).lower(
        jax.random.key(0)
    )
    return lowered.compile().memory_analysis().temp_size_in_bytes


def test_likelihood_is_not_evaluated_and_memory_is_bounded(monkeypatch):
    chunk = 64
    monkeypatch.setattr(model_module, "CONSTRAIN_BATCH_SIZE", chunk)
    compiled = compile_model(heavy_model, (HEAVY,))
    per_draw = HEAVY.size * HEAVY.dtype.itemsize
    small, large = _temp_bytes(compiled, 4 * chunk), _temp_bytes(compiled, 64 * chunk)
    # The factor value is unused, so no likelihood-sized buffer should exist at
    # all, let alone one per draw (a vmap over all draws would need GBs).
    assert large < per_draw, (small, large, per_draw)
    # Beyond the per-draw outputs/keys, temp memory must not grow with draws.
    assert large - small < 64 * chunk * 64, (small, large)
    positions = compiled.sample_prior(jax.random.key(1), 64 * chunk)
    assert positions["a"].shape == positions["s"].shape == (64 * chunk,)
    assert jnp.all(jnp.isfinite(positions["a"]))
    assert jnp.all(jnp.isfinite(positions["s"]))


def test_prior_moments_across_chunks(monkeypatch):
    monkeypatch.setattr(model_module, "CONSTRAIN_BATCH_SIZE", 1000)
    compiled = compile_model(mixed_model)
    n = 40_007  # not a multiple of the chunk size
    positions = compiled.sample_prior(jax.random.key(2), n)
    assert positions["u"].shape == (n, 2)
    samples = {k: np.asarray(v) for k, v in compiled.constrain(positions).items()}

    cases = {
        "mu": stats.norm(1.0, 2.0),
        "sigma": stats.halfnorm(scale=3.0),
        "u0": stats.uniform(-1.0, 5.0),
        "u1": stats.uniform(-1.0, 5.0),
    }
    values = {
        "mu": samples["mu"],
        "sigma": samples["sigma"],
        "u0": samples["u"][:, 0],
        "u1": samples["u"][:, 1],
    }
    for name, ref in cases.items():
        x = values[name]
        se = ref.std() / np.sqrt(n)
        assert abs(x.mean() - ref.mean()) < 5 * se, name
        assert abs(x.std() / ref.std() - 1.0) < 0.03, name
        assert stats.kstest(x, ref.cdf).pvalue > 1e-3, name

    # Independent draws: no repeats across chunks, no serial correlation.
    assert np.unique(samples["mu"]).size == n
    lag1 = np.corrcoef(samples["mu"][:-1], samples["mu"][1:])[0, 1]
    assert abs(lag1) < 5 / np.sqrt(n)
    cross = np.corrcoef(samples["u"][:, 0], samples["u"][:, 1])[0, 1]
    assert abs(cross) < 5 / np.sqrt(n)


def test_fewer_draws_than_one_chunk():
    compiled = compile_model(mixed_model)
    positions = compiled.sample_prior(jax.random.key(3), 5)
    assert positions["mu"].shape == (5,) and positions["u"].shape == (5, 2)
    assert np.unique(np.asarray(positions["mu"])).size == 5


_RSS_SCRIPT = """
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import numpyro, numpyro.distributions as dist
from numpyro_blackjax_samplers import compile_model

X = jnp.ones((200, 2000))  # 3.2 MB per likelihood evaluation

def model(x):
    a = numpyro.sample("a", dist.Normal(0.0, 1.0))
    s = numpyro.sample("s", dist.HalfNormal(1.0))
    numpyro.factor("ll", -0.5 * jnp.sum((x * a) ** 2) / s)

def peak_rss_mb():
    # VmHWM belongs to this process image (ru_maxrss would carry over the
    # parent's peak across fork/exec).
    with open("/proc/self/status") as f:
        line = next(l for l in f if l.startswith("VmHWM:"))
    return int(line.split()[1]) / 1024

compiled = compile_model(model, (X,))
jax.block_until_ready(compiled.prototype)
before = peak_rss_mb()
jax.block_until_ready(compiled.sample_prior(jax.random.key(0), 256))
print(peak_rss_mb() - before)
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/status"), reason="needs Linux /proc")
def test_eager_call_does_not_vmap_the_likelihood():
    # Called outside jit, a vmap over all 256 draws (what Predictive and a
    # vmapped unconstrain_fn did) needs 256 x 3.2 MB per likelihood
    # intermediate: about 0.8-3 GB of extra peak RSS. The fix needs ~tens of MB.
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    out = subprocess.run(
        [sys.executable, "-c", _RSS_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    extra_mb = float(out.stdout.strip().splitlines()[-1])
    assert extra_mb < 300, extra_mb
