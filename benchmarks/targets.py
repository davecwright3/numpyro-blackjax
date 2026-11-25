"""Benchmark targets and cached NUTS references shared by the benchmark scripts."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from mcmc_vs_nuts import TARGETS, run_nuts

jax.config.update("jax_enable_x64", True)


def flat(samples):
    """Flatten constrained draws keyed by site into an (n, p) array, sites sorted by name."""
    return np.concatenate(
        [np.asarray(v).reshape(v.shape[0], -1) for _, v in sorted(samples.items())],
        axis=1,
    )


def small_hierarchical(groups=20, per_group=20, seed=1):
    """24-D version of mcmc_vs_nuts.hierarchical_regression (400 observations)."""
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


ALL_TARGETS = {**TARGETS, "hier-regression-24d": small_hierarchical()}


def reference(model, name, path):
    """Posterior mean and sd of every scalar parameter from 4 NUTS chains of 5000 draws.

    The values are cached in the npz file at ``path``, because NUTS runs its
    chains one after another and is slow on a GPU. Also sets ``SITES`` to the
    model's sites.
    """
    import os

    cache = dict(np.load(path)) if path and os.path.exists(path) else {}
    if f"{name}/mean" not in cache:
        ref, _, _ = run_nuts(
            model, jax.random.key(1000), chains=4, warmup=1000, samples=5000
        )
        cache[f"{name}/sites"] = np.array(sorted(ref))
        xr = flat(
            {k: np.asarray(v).reshape((-1,) + v.shape[2:]) for k, v in ref.items()}
        )
        cache[f"{name}/mean"], cache[f"{name}/sd"] = xr.mean(0), xr.std(0)
        if path:
            np.savez(path, **cache)
    SITES[:] = [str(s) for s in cache[f"{name}/sites"]]
    return cache[f"{name}/mean"], cache[f"{name}/sd"]


SITES: list[str] = []
