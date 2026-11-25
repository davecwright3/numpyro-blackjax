"""ESS per second: NumPyro NUTS against many short ChEES chains.

NUTS runs --nuts-chains chains of 1000 warmup steps and 1000 draws, one after
another on one device, or in parallel over CPU cores with --chain-method
parallel. ESS comes from numpyro.diagnostics, as the minimum over parameters.
The time is that of a second run on the same MCMC object, with compilation
cached.

ChEES runs --chains chains in --superchains groups, with --samples draws per
chain. ESS is the standard multi-chain estimate over the whole ensemble, as
the minimum over parameters and the median over --runs seeds. With few draws
per chain this estimate sees autocorrelation only up to lag samples - 1. The
script therefore also prints an ESS by replication,
sd_ref^2 / var_runs(mean), which is accurate to about +-50% with 10 runs.
The time is the median over the runs after the first.

    python benchmarks/ess_per_second.py --samplers nuts chees
"""

import argparse
import time

import jax
import numpy as np
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS
from targets import ALL_TARGETS, SITES, flat, reference

from numpyro_blackjax_samplers import ChEES

jax.config.update("jax_enable_x64", True)

WARMUP = {"hier-regression-204d": 500}  # ChEES warmup; 200 elsewhere

p = argparse.ArgumentParser()
p.add_argument("--targets", nargs="*", default=list(ALL_TARGETS))
p.add_argument("--samplers", nargs="*", default=["nuts", "chees"])
p.add_argument("--chains", type=int, default=4096)
p.add_argument("--superchains", type=int, default=64)
p.add_argument("--samples", type=int, default=10)
p.add_argument("--runs", type=int, default=10)
p.add_argument("--ref", default="nuts_refs.npz")
p.add_argument("--nuts-chains", type=int, default=4)
p.add_argument(
    "--chain-method",
    default="sequential",
    choices=["sequential", "parallel"],
    help="parallel on CPU needs XLA_FLAGS=--xla_force_host_platform_device_count=N",
)
a = p.parse_args()

print(f"device {jax.devices()[0].platform} ({jax.devices()[0].device_kind})")
print(
    f"{'target':22s} {'sampler':28s} {'min ESS':>9s} {'seconds':>8s} {'ESS/s':>9s}  notes"
)
for name in a.targets:
    model = ALL_TARGETS[name]
    ref_mean, ref_sd = reference(model, name, a.ref)
    if "nuts" in a.samplers:
        mcmc = MCMC(
            NUTS(model),
            num_warmup=1000,
            num_samples=1000,
            num_chains=a.nuts_chains,
            chain_method=a.chain_method,
            progress_bar=False,
        )
        mcmc.run(jax.random.key(1))
        t = time.perf_counter()
        mcmc.run(jax.random.key(0))
        samples = mcmc.get_samples(group_by_chain=True)
        jax.block_until_ready(samples)
        s = time.perf_counter() - t
        ess = min(
            float(np.min(effective_sample_size(np.asarray(v))))
            for k, v in samples.items()
            if k in SITES
        )
        label = f"NUTS {a.nuts_chains} x 1000 ({a.chain_method})"
        print(f"{name:22s} {label:28s} {ess:9.0f} {s:8.2f} {ess / s:9.0f}", flush=True)
    if "chees" in a.samplers:
        warmup = WARMUP.get(name, 200)
        sampler = ChEES(
            model,
            num_chains=a.chains,
            superchains=a.superchains,
            num_warmup=warmup,
            num_samples=a.samples,
        )
        means, secs, ens = [], [], []
        for seed in range(a.runs + 1):
            t = time.perf_counter()
            r = sampler.run(jax.random.key(seed))
            by_chain = {
                k: v
                for k, v in r.get_samples(group_by_chain=True).items()
                if k in SITES
            }
            jax.block_until_ready(by_chain)
            secs.append(time.perf_counter() - t)
            x = flat({k: v.reshape((-1,) + v.shape[2:]) for k, v in by_chain.items()})
            means.append(x.mean(0))
            # standard multi-chain ESS over the whole ensemble, not timed
            ens.append(
                min(
                    float(np.min(effective_sample_size(np.asarray(v))))
                    for v in by_chain.values()
                )
            )
        means, s = np.stack(means[1:]), float(np.median(secs[1:]))
        ess_rep = ref_sd**2 / means.var(0, ddof=1)
        ess = float(np.median(ens[1:]))
        label = f"ChEES {a.chains}x{a.samples} (warmup {warmup})"
        print(
            f"{name:22s} {label:28s} {ess:9.0f} {s:8.2f} {ess / s:9.0f}  "
            f"ensemble ESS (median over runs); replication ESS min {ess_rep.min():.0f}; "
            f"{a.chains * a.samples} draws",
            flush=True,
        )
