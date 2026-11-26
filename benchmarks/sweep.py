"""Sweep target_ess, num_particles and num_mcmc_steps on one mixture target.

Tests the hypothesis that more temperature steps after the modes separate
increase the mode-weight variance, because resampling noise accumulates while
HMC cannot move particles between modes.
"""

import argparse

import jax
import numpy as np
from common import fmt, summarise, target

from numpyro_blackjax_samplers import TemperedSMC, hmc_mutation

p = argparse.ArgumentParser()
p.add_argument("--target", default="10d-equal")
p.add_argument("--metric", default="fisher_diag")
p.add_argument("--runs", type=int, default=16)
a = p.parse_args()
mix = target(a.target)
print(f"== {a.target}, {a.metric}", flush=True)


def one(label, num_particles=2000, target_ess=0.9, num_mcmc_steps=5):
    r = TemperedSMC(
        mix.model,
        num_particles=num_particles,
        mutation=hmc_mutation(
            a.metric, num_mcmc_steps=num_mcmc_steps, global_move=None
        ),
        target_ess=target_ess,
        num_independent_runs=a.runs,
        max_steps=1000,
    ).run(jax.random.key(0))
    grads = num_mcmc_steps * np.nansum(np.asarray(r.history.num_integration_steps), 1)
    row = summarise(mix, r.particles["x"], r.log_Z, grads)
    row["steps"] = float(np.mean(r.num_steps))
    ratio = row["w_rms"] / row["w_rms_iid"]
    print(f"  {label:22s} {fmt(row)} | rms/iid {ratio:.1f}", flush=True)


for t in (0.5, 0.7, 0.9, 0.97, 0.99):
    one(f"target_ess={t}", target_ess=t)
for n in (500, 8000):
    one(f"num_particles={n}", num_particles=n)
for m in (1, 2, 20):
    one(f"num_mcmc_steps={m}", num_mcmc_steps=m)
