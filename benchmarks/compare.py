"""TemperedSMC, PersistentSMC and Blackjax's adaptive tempered SMC on mixtures.

All samplers get the same targets, particles, seeds and MCMC sweeps per
temperature. Each row reports the errors with the gradient evaluations per
particle.
"""

import argparse
import time

import jax
import numpy as np
from blackjax_baseline import run_blackjax
from common import TARGETS, fmt, summarise, target

from numpyro_blackjax_samplers import PersistentSMC, TemperedSMC

p = argparse.ArgumentParser()
p.add_argument("--targets", nargs="*", default=list(TARGETS))
p.add_argument("--samplers", nargs="*", default=["blackjax", "tsmc", "tsmc+gmm", "ps", "ps+gmm"])
p.add_argument("--runs", type=int, default=16)
p.add_argument("--particles", type=int, default=2000)
a = p.parse_args()
N, R = a.particles, a.runs


def grads_of(r, extra_per_sweep=0):
    L = np.nan_to_num(np.asarray(r.num_integration_steps, float))
    steps = (L > 0).sum(1)
    return 5 * (L.sum(1) + extra_per_sweep * steps)


for name in a.targets:
    mix = target(name)
    print(f"== {name}: weights {mix.posterior_weights.round(3)}, log Z {mix.log_Z:.3f}", flush=True)
    for s in a.samplers:
        t = time.time()
        if s == "blackjax":
            x, log_Z, n, grads = run_blackjax(mix.model, jax.random.key(0), num_particles=N, num_runs=R)
            row = summarise(mix, x["x"], log_Z, grads)
            row["steps"] = float(np.mean(n))
        else:
            gm = "auto" if s.endswith("+gmm") else None
            if s.startswith("tsmc"):
                r = TemperedSMC(mix.model, num_particles=N, num_independent_runs=R, global_move=gm).run(jax.random.key(0))
                x = r.particles["x"]
            else:
                r = PersistentSMC(mix.model, num_particles=N, num_independent_runs=R, global_move=gm, max_steps=80).run(jax.random.key(0))
                x = np.stack([np.asarray(r.get_samples(run=i)["x"]) for i in range(R)])
            row = summarise(mix, x, r.log_Z, grads_of(r, 1 if gm else 0))
            row["steps"] = float(np.mean(r.num_steps))
        print(f"  {s:9s} {fmt(row)} | {time.time() - t:.0f}s", flush=True)
