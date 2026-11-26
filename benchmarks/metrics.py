"""TemperedSMC on Gaussian mixtures: mode-weight and log Z error per metric."""

import argparse
import time

import jax
import numpy as np
from common import TARGETS, fmt, summarise, target

from numpyro_blackjax_samplers import TemperedSMC, hmc_mutation

p = argparse.ArgumentParser()
p.add_argument("--targets", nargs="*", default=list(TARGETS))
p.add_argument(
    "--metrics",
    nargs="*",
    default=["fisher_diag", "variance_diag", "score_diag", "dense"],
)
p.add_argument("--runs", type=int, default=16)
p.add_argument("--particles", type=int, default=2000)
p.add_argument("--mcmc-steps", type=int, default=5)
p.add_argument("--target-ess", type=float, default=0.9)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

for name in a.targets:
    mix = target(name)
    print(
        f"== {name}: weights {mix.posterior_weights.round(3)}, log Z {mix.log_Z:.3f}",
        flush=True,
    )
    for metric in a.metrics:
        t = time.time()
        r = TemperedSMC(
            mix.model,
            num_particles=a.particles,
            mutation=hmc_mutation(
                metric, num_mcmc_steps=a.mcmc_steps, global_move=None
            ),
            target_ess=a.target_ess,
            num_independent_runs=a.runs,
        ).run(jax.random.key(a.seed))
        grads = a.mcmc_steps * np.nansum(np.asarray(r.history.num_integration_steps), 1)
        row = summarise(mix, r.particles["x"], r.log_Z, grads)
        row["steps"] = float(np.mean(r.num_steps))
        print(
            f"  {metric:14s} {fmt(row)} | acc {np.nanmean(r.history.acceptance_rate):.2f} | {time.time() - t:.0f}s",
            flush=True,
        )
