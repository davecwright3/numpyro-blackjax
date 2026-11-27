"""Is the "batches" TI error calibrated on a Neyman ladder with one chain per direction?

    pixi run python benchmarks/ti_batches.py --seeds 32 --out DIR

Question note: devnotes/experiments/2026-11-27-ti-batches-error.md (private notes).
Target: the 20-D conjugate Gaussian (the TI tests' case 5, as in ti_lag.py), 2 chains
(one per direction), ti_error "batches". For each seed: tune once; run a linear ladder
of --rungs rungs; and the adaptive default by hand: a linear round of --first rungs, then
neyman_ladder(first, --rungs) with its default "groups" method. Prints one JSON object per
(seed, ladder) with the estimate, each direction's sum and "batches" error. With --out,
also saves each run's betas and Delta trace as DIR/seed<k>_<ladder>.npz for re-analysis.

With --fixed K, the tuning and the first round (so both ladders) come from seed K once,
and only the key of the sweep on each ladder changes with the seed: the spread over seeds
is then the spread that the "batches" error claims to estimate.
"""

import argparse
import json
import pathlib
import time

import jax
import numpy as np
from ti_lag import data, gaussian_model, log_evidence

from numpyro_blackjax import ThermodynamicIntegration, ladder_linear, neyman_ladder
from numpyro_blackjax.ti.estimators import batches_error

jax.config.update("jax_enable_x64", True)
DIM = 20


def record(r, num_groups):
    betas = np.asarray(r.betas)
    delta = np.asarray(r.trace["delta"])
    sums = np.asarray(r.ti_sums)
    value, error, method = r.estimates["ti"]
    assert method == "batches", method
    errs = [float(batches_error(betas, delta[d], num_groups)) for d in range(2)]
    return (
        {
            "ti": float(value),
            "ti_err": float(error),
            "ti_up": float(sums[0].mean()),
            "ti_down": float(sums[1].mean()),
            "err_up": errs[0],
            "err_down": errs[1],
            "gap": float(r.gap[0]),
        },
        betas,
        delta,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rungs", type=int, default=20_000)
    p.add_argument("--first", type=int, default=250)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--num-chains", type=int, default=2)
    p.add_argument("--num-groups", type=int, default=10)
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--fixed", type=int, default=None)
    args = p.parse_args()

    y = data(DIM)
    truth = log_evidence(y)
    print(json.dumps({"truth": truth, "args": {**vars(args), "out": str(args.out)}}))

    def sampler(ladder):
        return ThermodynamicIntegration(
            gaussian_model,
            num_chains=args.num_chains,
            ladder=ladder,
            ti_error="batches",
            num_groups=args.num_groups,
            store_trace=True,
        )

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)

    def setup(seed):
        tune_key, run_key = jax.random.split(jax.random.key(seed))
        tuning = sampler(ladder_linear(args.rungs)).tune(tune_key, y)
        first = sampler(ladder_linear(args.first)).run(
            jax.random.fold_in(run_key, 1), y, tuning=tuning
        )
        ladders = {
            "linear": ladder_linear(args.rungs),
            "neyman": neyman_ladder(first, args.rungs),
        }
        return tuning, ladders

    if args.fixed is not None:
        fixed = setup(args.fixed)
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        tuning, ladders = fixed if args.fixed is not None else setup(seed)
        run_key = jax.random.split(jax.random.key(seed))[1]
        for name, ladder in ladders.items():
            t0 = time.perf_counter()
            r = sampler(ladder).run(jax.random.fold_in(run_key, 2), y, tuning=tuning)
            row, betas, delta = record(r, args.num_groups)
            row = {"seed": seed, "ladder": name, **row}
            if args.out is not None:
                np.savez(args.out / f"seed{seed}_{name}.npz", betas=betas, delta=delta)
            print(json.dumps(row | {"wall_s": time.perf_counter() - t0}), flush=True)


if __name__ == "__main__":
    main()
