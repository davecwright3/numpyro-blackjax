"""Many chains, few draws: ChEES wall time and convergence by warmup length.

For each target, runs ChEES with --chains chains in --superchains groups and
--samples draws per chain, for several warmup lengths. Reports wall time of a
second run (compilation cached), total gradients per chain, nested R-hat
(ArviZ), and the worst error of posterior means (in reference sds) and sds
against the cached NUTS references of targets.py.

    python benchmarks/short_chains.py --ref nuts_refs.npz
"""

import argparse
import time

import arviz as az
import jax
import numpy as np
from targets import ALL_TARGETS, SITES, flat, reference

from numpyro_blackjax_samplers import ChEES

jax.config.update("jax_enable_x64", True)

p = argparse.ArgumentParser()
p.add_argument("--targets", nargs="*", default=list(ALL_TARGETS))
p.add_argument("--chains", type=int, default=4096)
p.add_argument("--superchains", type=int, default=64)
p.add_argument("--warmups", nargs="*", type=int, default=[200, 500, 1000])
p.add_argument("--samples", nargs="*", type=int, default=[10])
p.add_argument("--ref", default="nuts_refs.npz")
a = p.parse_args()

print(
    f"device {jax.devices()[0].device_kind}, {a.chains} chains in {a.superchains} superchains"
)
print(
    f"{'target':22s} {'warmup':>6s} {'draws':>5s} {'seconds':>8s} {'grads/chain':>11s} "
    f"{'nested rhat':>11s} {'max|dmean|/sd':>13s} {'max sd err':>10s}  notes"
)
for name in a.targets:
    model = ALL_TARGETS[name]
    ref_mean, ref_sd = reference(model, name, a.ref)
    for warmup in a.warmups:
        for samples in a.samples:
            sampler = ChEES(
                model,
                num_chains=a.chains,
                superchains=a.superchains,
                num_warmup=warmup,
                num_samples=samples,
            )
            sampler.run(jax.random.key(1))  # compile
            t = time.perf_counter()
            r = sampler.run(jax.random.key(0))
            jax.block_until_ready(r.positions)
            s = time.perf_counter() - t
            by_chain = {
                k: np.asarray(v)
                for k, v in r.get_samples(group_by_chain=True).items()
                if k in SITES
            }
            nr = az.rhat_nested(by_chain, superchain_ids=list(r.superchain_ids))
            nrmax = max(float(np.max(np.asarray(v))) for v in nr.values())
            x = flat({k: v.reshape((-1,) + v.shape[2:]) for k, v in by_chain.items()})
            dmean = float(np.max(np.abs(x.mean(0) - ref_mean) / ref_sd))
            sd_err = float(np.max(np.abs(x.std(0) / ref_sd - 1)))
            grads = (
                r.num_warmup_gradients + float(r.num_integration_steps.sum()) / a.chains
            )
            print(
                f"{name:22s} {warmup:6d} {samples:5d} {s:8.2f} {grads:11.0f} {nrmax:11.3f} {dmean:13.3f} {sd_err:10.3f}  "
                f"step {float(r.parameters['step_size']):.3g}, L {float(r.parameters['num_leapfrog_steps']):.1f}, div {int(r.num_divergent)}",
                flush=True,
            )
