"""Gradient throughput of ChEES and TemperedSMC as the batch grows.

For each target and batch size, runs the sampler twice and times the second
run (compilation excluded), reporting gradient evaluations per second. Use
it to pick a batch size that saturates the device before comparing samplers.

    python benchmarks/gpu_throughput.py --dtype float32 --targets logistic-25d
"""

import argparse
import time

p = argparse.ArgumentParser()
p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
p.add_argument("--targets", nargs="*", default=["logistic-25d", "hier-regression-204d"])
p.add_argument("--chains", nargs="*", type=int, default=[64, 256, 1024, 4096, 16384])
p.add_argument("--particles", nargs="*", type=int, default=[1024, 4096, 16384, 65536])
a = p.parse_args()

import jax

jax.config.update("jax_enable_x64", a.dtype == "float64")
jax.config.update("jax_default_matmul_precision", "highest")

from targets import ALL_TARGETS

from numpyro_blackjax_samplers import ChEES, TemperedSMC


def timed(fn):
    fn()
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


print(f"device {jax.devices()[0].device_kind}, {a.dtype}")
print(
    f"{'target':22s} {'sampler':22s} {'seconds':>8s} {'grads':>10s} {'grads/s':>10s}  notes"
)
for name in a.targets:
    model = ALL_TARGETS[name]
    for n in a.chains:

        def run():
            r = ChEES(model, num_chains=n, num_warmup=200, num_samples=200).run(
                jax.random.key(0)
            )
            jax.block_until_ready(r.positions)
            return r

        try:
            r, s = timed(run)
        except Exception as e:  # such as running out of device memory
            print(
                f"{name:22s} {'ChEES x' + str(n):22s} failed: {type(e).__name__}",
                flush=True,
            )
            break
        g = n * r.num_warmup_gradients + float(r.num_integration_steps.sum())
        print(
            f"{name:22s} {'ChEES x' + str(n):22s} {s:8.2f} {g:10.3g} {g / s:10.3g}  acc {float(r.acceptance_rate.mean()):.2f}",
            flush=True,
        )
    for n in a.particles:

        def run():
            r = TemperedSMC(model, num_particles=n).run(jax.random.key(0))
            jax.block_until_ready(r.log_Z)
            return r

        try:
            r, s = timed(run)
        except Exception as e:
            print(
                f"{name:22s} {'TemperedSMC ' + str(n):22s} failed: {type(e).__name__}",
                flush=True,
            )
            break
        k = int(r.num_steps[0])
        g = n * 5 * float(r.history.num_integration_steps[0, :k].sum())
        print(
            f"{name:22s} {'TemperedSMC ' + str(n):22s} {s:8.2f} {g:10.3g} {g / s:10.3g}  {k} temps",
            flush=True,
        )
