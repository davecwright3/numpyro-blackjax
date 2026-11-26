"""Mode-weight error with and without the GMM independence move."""

import argparse
import time

import jax
import numpy as np
from common import TARGETS, fmt, summarise, target

from numpyro_blackjax_samplers import TemperedSMC, gmm_move, hmc_mutation

p = argparse.ArgumentParser()
p.add_argument("--targets", nargs="*", default=list(TARGETS))
p.add_argument("--metric", default="fisher_diag")
p.add_argument("--runs", type=int, default=16)
p.add_argument("--particles", type=int, default=2000)
p.add_argument("--components", type=int, default=4)
a = p.parse_args()

for name in a.targets:
    mix = target(name)
    print(f"== {name}: weights {mix.posterior_weights.round(3)}", flush=True)
    for label, move in (
        ("hmc", None),
        ("hmc+gmm", gmm_move(num_components=a.components)),
    ):
        t = time.time()
        r = TemperedSMC(
            mix.model,
            num_particles=a.particles,
            mutation=hmc_mutation(a.metric, global_move=move),
            num_independent_runs=a.runs,
        ).run(jax.random.key(0))
        grads = 5 * np.nansum(np.asarray(r.history.num_integration_steps), 1)
        row = summarise(mix, r.particles["x"], r.log_Z, grads)
        row["steps"] = float(np.mean(r.num_steps))
        ga = np.asarray(r.history.global_acceptance_rate)
        n = int(r.num_steps[0])
        acc = (
            f" | gmm acc first/mid/last {ga[0, 0]:.2f}/{ga[0, n // 2]:.2f}/{ga[0, n - 1]:.2f}"
            if move
            else ""
        )
        print(f"  {label:8s} {fmt(row)}{acc} | {time.time() - t:.0f}s", flush=True)
