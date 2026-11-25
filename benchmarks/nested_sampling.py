"""NestedSampling on the multimodal benchmark targets, against their analytic log Z.

For each target the script runs NestedSampling with --runs seeds. It reports
the error of log Z and of the posterior weight of the first mode, in the same
format as benchmarks/global_move.py. The weight comes from 2000 resampled
draws per run. The script also prints the mean of the log_Z_err that each run
reports, to compare with the scatter of log Z between runs.
"""

import argparse
import time

import jax
import numpy as np
from common import TARGETS, fmt, summarise, target

from numpyro_blackjax_samplers import NestedSampling

p = argparse.ArgumentParser()
p.add_argument("--targets", nargs="*", default=list(TARGETS))
p.add_argument("--runs", type=int, default=8)
p.add_argument("--live", type=int, default=1000)
p.add_argument("--delete", type=int, default=None)
p.add_argument("--inner-steps", type=int, default=None)
a = p.parse_args()

for name in a.targets:
    mix = target(name)
    print(f"== {name}: weights {mix.posterior_weights.round(3)}", flush=True)
    t = time.time()
    xs, log_Z, reported, evals, steps = [], [], [], [], []
    for seed in range(a.runs):
        r = NestedSampling(
            mix.model,
            num_live=a.live,
            num_delete=a.delete,
            num_inner_steps=a.inner_steps,
        ).run(jax.random.key(seed))
        xs.append(np.asarray(r.get_samples(jax.random.key(10_000 + seed), 2000)["x"]))
        log_Z.append(float(r.log_Z))
        reported.append(float(r.log_Z_err))
        evals.append(r.num_likelihood_evaluations)
        steps.append(r.num_steps)
    row = summarise(mix, np.stack(xs), np.array(log_Z))
    print(
        f"  NS {a.live} live, delete {r.num_delete}, {r.num_inner_steps} inner steps: {fmt(row)} | "
        f"reported err {np.mean(reported):.3f} | likelihood evals/run {np.mean(evals):.3g} | "
        f"steps {np.mean(steps):.0f} | {(time.time() - t) / a.runs:.0f}s/run",
        flush=True,
    )
