"""PersistentSMC against ChEES on the targets of mcmc_vs_nuts.py.

PersistentSMC returns a weighted ensemble and ChEES returns correlated chains,
so the ESS estimates of the two samplers are not comparable. Instead the
script runs each sampler R times with independent seeds. For each scalar
parameter, the spread of the posterior-mean estimates across runs gives an
effective sample size by replication,

    ESS_rep = sd_ref^2 / var_runs(mean estimate),

where sd_ref is the posterior sd from a long NUTS reference. The table
reports:

- the minimum and median of ESS_rep over parameters;
- total gradients per run, including ChEES warmup and the whole
  PersistentSMC tempering schedule;
- the median wall time per run, compilation included, since every run
  recompiles;
- the largest bias of the run-averaged mean, divided by its standard error
  sd_ref / sqrt(R * ESS_rep) combined with the error of the NUTS reference;
- the worst relative error of the run-averaged posterior sd;
- the log-evidence spread of PersistentSMC.

PersistentSMC gradients are counted as particles x MCMC sweeps x leapfrog
steps per temperature, using the leapfrog count of the last sweep at each
temperature. Likelihood-only evaluations for reweighting and for the global
move are not counted.

    pixi run python benchmarks/smc_vs_chees.py --quick          # ~2 min
    pixi run python benchmarks/smc_vs_chees.py [--targets ...] [--runs 8]

The full 204-D hierarchical target (4000 observations) takes over an hour
for PersistentSMC with 4096 particles on CPU; leave it out of quick checks.
"""

import argparse
import statistics
import sys
import time

import jax
import numpy as np
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from mcmc_vs_nuts import TARGETS, run_nuts

from numpyro_blackjax_samplers import ChEES, PersistentSMC

jax.config.update("jax_enable_x64", True)


def flat(samples):
    """Flatten constrained draws keyed by site into an (n, p) array, sites sorted by name."""
    return np.concatenate(
        [np.asarray(v).reshape(v.shape[0], -1) for _, v in sorted(samples.items())], axis=1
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
WARMUP = SAMPLES = 1000


def chees_run(model, key, chains):
    t = time.perf_counter()
    r = ChEES(model, num_chains=chains, num_warmup=WARMUP, num_samples=SAMPLES).run(key)
    x = flat({k: v for k, v in r.get_samples().items() if k in SITES})
    s = time.perf_counter() - t
    grads = chains * r.num_warmup_gradients + float(r.num_integration_steps.sum())
    return x.mean(0), x.std(0), grads, s, f"L {float(r.parameters['num_leapfrog_steps']):.1f}", None


def smc_run(model, key, particles):
    t = time.perf_counter()
    r = PersistentSMC(model, num_particles=particles, num_mcmc_steps=NUM_MCMC_STEPS).run(key)
    samples, log_w = r.weighted_samples(0)
    x = flat({k: v for k, v in samples.items() if k in SITES})
    w = np.exp(np.asarray(log_w) - np.max(np.asarray(log_w)))
    w /= w.sum()
    mean = w @ x
    sd = np.sqrt(w @ (x - mean) ** 2)
    s = time.perf_counter() - t
    n = int(r.num_steps[0])
    steps = np.asarray(r.num_integration_steps[0, :n], dtype=float)
    grads = particles * NUM_MCMC_STEPS * steps.sum()
    note = f"{n} temps, ESS {float(r.final_ess[0]):.0f}, L {statistics.median(steps):.0f}"
    if bool(r.reached_max_steps[0]):
        note += ", HIT max_steps"
    return mean, sd, grads, s, note, float(r.log_Z[0])


NUM_MCMC_STEPS = 5  # PersistentSMC's default


def reference(model, name, path):
    """Posterior mean and sd of every scalar parameter from 4 NUTS chains of 5000 draws.

    The values are cached in the npz file at ``path``, because NUTS runs its
    chains one after another and is slow on a GPU. Also sets ``SITES`` to the
    model's sites.
    """
    import os

    cache = dict(np.load(path)) if path and os.path.exists(path) else {}
    if f"{name}/mean" not in cache:
        ref, _, _ = run_nuts(model, jax.random.key(1000), chains=4, warmup=1000, samples=5000)
        cache[f"{name}/sites"] = np.array(sorted(ref))
        xr = flat({k: np.asarray(v).reshape((-1,) + v.shape[2:]) for k, v in ref.items()})
        cache[f"{name}/mean"], cache[f"{name}/sd"] = xr.mean(0), xr.std(0)
        if path:
            np.savez(path, **cache)
    SITES[:] = [str(s) for s in cache[f"{name}/sites"]]
    return cache[f"{name}/mean"], cache[f"{name}/sd"]
SITES: list[str] = []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="*", default=list(TARGETS))
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--chees-chains", type=int, default=64)
    p.add_argument("--particles", type=int, default=4096)
    p.add_argument("--samplers", nargs="*", default=["chees", "smc"], choices=["chees", "smc"])
    p.add_argument("--ref", default=None,
                   help="npz cache of NUTS reference means and sds, computed and saved if missing")
    p.add_argument("--quick", action="store_true",
                   help="eight schools + 24-D hierarchical, 4 runs, 32 chains x 500/500, 1024 particles (~2 min)")
    a = p.parse_args()
    global WARMUP, SAMPLES
    if a.quick:
        a.targets = ["eight-schools-nc", "hier-regression-24d"]
        a.runs, a.chees_chains, a.particles = 4, 32, 1024
        WARMUP = SAMPLES = 500
    print(f"device {jax.devices()[0].platform}, {a.runs} runs per sampler")
    print(f"{'target':22s} {'sampler':16s} {'ESSrep min':>10s} {'med':>7s} {'grads/run':>10s} "
          f"{'grads/ESS':>10s} {'s/run':>6s} {'ESS/s':>7s} {'bias/se':>8s} {'sd err':>7s}  notes")
    for name in a.targets:
        model = ALL_TARGETS[name]
        ref_mean, ref_sd = reference(model, name, a.ref)
        runners = {}
        if "chees" in a.samplers:
            runners[f"ChEES x{a.chees_chains}"] = lambda k: chees_run(model, k, a.chees_chains)
        if "smc" in a.samplers:
            runners[f"PersistentSMC {a.particles}"] = lambda k: smc_run(model, k, a.particles)
        for label, run in runners.items():
            outs = []
            for seed in range(a.runs):
                outs.append(run(jax.random.key(seed)))
                print(f"  .. {name} {label} run {seed + 1}/{a.runs}: {outs[-1][3]:.1f} s", file=sys.stderr, flush=True)
            means = np.stack([o[0] for o in outs])
            sds = np.stack([o[1] for o in outs])
            ess = ref_sd**2 / means.var(0, ddof=1)
            grads = float(np.mean([o[2] for o in outs]))
            secs = float(np.median([o[3] for o in outs]))
            se = ref_sd / np.sqrt(a.runs * ess)
            bias = np.max(np.abs(means.mean(0) - ref_mean) / np.sqrt(se**2 + ref_sd**2 / 5000))
            sd_err = np.max(np.abs(sds.mean(0) / ref_sd - 1))
            note = outs[0][4]
            if outs[0][5] is not None:
                lz = np.array([o[5] for o in outs])
                note += f", logZ sd {lz.std(ddof=1):.3f}"
            print(f"{name:22s} {label:16s} {ess.min():10.0f} {np.median(ess):7.0f} {grads:10.3g} "
                  f"{grads / ess.min():10.0f} {secs:6.1f} {ess.min() / secs:7.0f} {bias:8.2f} {sd_err:7.3f}  {note}",
                  flush=True)


if __name__ == "__main__":
    main()
