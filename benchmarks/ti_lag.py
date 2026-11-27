"""Lag bias of thermodynamic integration: rungs versus trajectory length.

    pixi run python benchmarks/ti_lag.py --rungs 250 1000 4000 --scales 1 4 16 --seeds 16

Question note: devnotes/experiments/2026-11-27-ti-lag.md (private notes).
Target: the 20-D conjugate Gaussian of tests/test_tempered_gaussian.py, from the prior
to the posterior (the TI tests' case 5). One tuning per seed, reused for every
configuration; the trajectory length is multiplied by each scale after tuning.
Prints one JSON object per (seed, ladder, rungs, scale).
"""

import argparse
import itertools
import json
import time

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import logsumexp

from numpyro_blackjax import ThermodynamicIntegration, ladder_linear, ladder_power

jax.config.update("jax_enable_x64", True)

# Same model and data as tests/test_tempered_gaussian.py.
PRIOR_SD, NUM_OBS, DIM = 3.0, 20, 20


def gaussian_model(y):
    mu = numpyro.sample(
        "mu", dist.Normal(0.0, PRIOR_SD).expand([y.shape[1]]).to_event(1)
    )
    numpyro.sample("y", dist.Normal(mu, 1.0).to_event(1), obs=y)


def data(dim):
    return 1.0 + jax.random.normal(jax.random.key(0), (NUM_OBS, dim))


def log_evidence(y):
    n = y.shape[0]
    marginal = dist.MultivariateNormal(
        jnp.zeros(n), jnp.eye(n) + PRIOR_SD**2 * jnp.ones((n, n))
    )
    return float(sum(marginal.log_prob(y[:, j]) for j in range(y.shape[1])))


def stepping_stone(betas, delta):
    """Upward and downward SS estimates of log(Z1/Z0) from the Delta trace.

    delta: (2, chains, rungs). Upward draws at rung j bridge to j+1; downward
    draws at rung j bridge to j-1.
    """
    gaps = jnp.diff(betas)
    m = delta.shape[1]
    up = logsumexp(gaps[None, :] * delta[0, :, :-1], axis=0) - jnp.log(m)
    down = logsumexp(-gaps[None, :] * delta[1, :, 1:], axis=0) - jnp.log(m)
    return float(up.sum()), float(-down.sum())


def make_ladder(shape, n):
    """``"linear"`` or ``"power<alpha>"`` (Beta(alpha, 1) quantiles)."""
    if shape == "linear":
        return ladder_linear(n)
    if shape.startswith("power"):
        return ladder_power(n, float(shape[len("power") :]))
    raise ValueError(f"unknown ladder {shape!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rungs", type=int, nargs="+", default=[250, 1000, 4000])
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 4.0, 16.0])
    p.add_argument("--ladders", nargs="+", default=["linear", "power0.3"])
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--num-chains", type=int, default=64)
    args = p.parse_args()

    y = data(DIM)
    truth = log_evidence(y)
    print(json.dumps({"truth": truth, "args": vars(args)}), flush=True)
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        key = jax.random.key(seed)
        tune_key, run_key = jax.random.split(key)
        base = ThermodynamicIntegration(
            gaussian_model, num_chains=args.num_chains, ladder=args.rungs[0]
        )
        t0 = time.perf_counter()
        tuning = base.tune(tune_key, y)
        tune_s = time.perf_counter() - t0
        for shape, n, scale in itertools.product(args.ladders, args.rungs, args.scales):
            sampler = ThermodynamicIntegration(
                gaussian_model,
                num_chains=args.num_chains,
                ladder=make_ladder(shape, n),
                store_trace=True,
            )
            t = tuning._replace(trajectory_length=tuning.trajectory_length * scale)
            t0 = time.perf_counter()
            r = sampler.run(run_key, y, tuning=t)
            jax.block_until_ready(r.log_Z)
            wall = time.perf_counter() - t0
            ss_up, ss_down = stepping_stone(r.betas, r.trace["delta"])
            est = {k: (float(v[0]), float(v[1])) for k, v in r.estimates.items()}
            sweep_grads = float(r.num_gradients - t.num_gradients)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "ladder": shape,
                        "rungs": n,
                        "scale": scale,
                        "ti": est["ti"][0],
                        "ti_err": est["ti"][1],
                        "ti_up": float(jnp.mean(r.ti_sums[0])),
                        "ti_down": float(jnp.mean(r.ti_sums[1])),
                        "ais": est["ais"][0],
                        "ais_err": est["ais"][1],
                        "bar": est["bar"][0],
                        "bar_err": est["bar"][1],
                        "ss": 0.5 * (ss_up + ss_down),
                        "ss_up": ss_up,
                        "ss_down": ss_down,
                        "gap": float(r.gap[0]),
                        "acceptance": float(jnp.mean(r.acceptance_rate)),
                        "sweep_grads_per_chain": sweep_grads / args.num_chains,
                        "tune_grads": float(t.num_gradients),
                        "trajectory_length": [float(v) for v in t.trajectory_length],
                        "step_size": [float(v) for v in t.step_size],
                        "wall_s": wall,
                        "tune_s": tune_s,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
