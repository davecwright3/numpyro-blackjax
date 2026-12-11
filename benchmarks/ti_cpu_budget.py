"""Accuracy per CPU second: one chain per direction against a few chains.

    pixi run python benchmarks/ti_cpu_budget.py --setup A --target toy --rungs 100000

Question note: devnotes/experiments/2026-11-27-ti-batches-error.md (private notes),
section "accuracy per CPU second". Setups:
  A: tune and sweep with 2 chains; error by the paper's recipe (groups of --group rungs).
  B: tune with --tune-chains chains, keep one pilot end state per direction, sweep with 2
     chains; the paper's error. Slicing Tuning's positions is a benchmark hack: the
     package has no option to tune with more chains than it sweeps.
  C: tune and sweep with --chains chains; error log_Z_err (spread over chains).
Each run is the adaptive default (250 linear rungs, then a Neyman round of --rungs),
re-tuned per seed. One untimed warm-up run first excludes compilation. Prints one JSON
line per seed: estimate, error, gap, gradients, wall seconds.
"""

import argparse
import json
import time

import jax
import numpy as np
from ti_neyman import target
from ti_paper_error_reanalysis import paper_error



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", choices=["A", "B", "C"], required=True)
    p.add_argument("--target", choices=["toy", "gaussian"], required=True)
    p.add_argument("--rungs", type=int, required=True)
    p.add_argument("--chains", type=int, default=16)
    p.add_argument("--tune-chains", type=int, default=16)
    p.add_argument("--group", type=int, default=10_000)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--first-seed", type=int, default=32)
    p.add_argument("--x32", action="store_true", help="float32 instead of float64")
    args = p.parse_args()
    jax.config.update("jax_enable_x64", not args.x32)

    paper = args.setup in ("A", "B")
    sweep_chains = 2 if paper else args.chains
    tune_chains = {"A": 2, "B": args.tune_chains, "C": args.chains}[args.setup]
    make, model_args, _, truth = target(
        args.target, sweep_chains, store_trace=paper
    )
    make_tuner, _, tune_init, _ = target(args.target, tune_chains)
    sampler = make(args.rungs)
    tuner = make_tuner(args.rungs)
    print(
        json.dumps(
            {"truth": truth, "args": vars(args), "devices": str(jax.devices())}
        )
    )

    def one(seed):
        key = jax.random.key(seed)
        tune_key = jax.random.split(key, 3)[0]
        t0 = time.perf_counter()
        tuning = tuner.tune(tune_key, *model_args, init=tune_init)
        jax.block_until_ready(tuning)
        tune_s = time.perf_counter() - t0
        if args.setup == "B":
            tuning = tuning._replace(
                positions_beta0=tuning.positions_beta0[:1],
                positions_beta1=tuning.positions_beta1[:1],
            )
        r = sampler.run(key, *model_args, tuning=tuning)
        value = float(r.estimates["ti"][0])  # blocks until done
        if paper:
            betas = np.asarray(r.betas, dtype=float)
            delta = np.asarray(r.trace["delta"], dtype=float)
            errs = [paper_error(betas, delta[d], args.group) for d in (0, 1)]
            error = 0.5 * float(np.hypot(*errs))
        else:
            error = float(r.log_Z_err)
        wall = time.perf_counter() - t0
        sums = np.asarray(r.ti_sums)
        return {
            "seed": seed,
            "ti": value,
            "error": error,
            "ti_up": float(sums[0].mean()),
            "ti_down": float(sums[1].mean()),
            "gap": float(r.gap[0]),
            "bar": float(r.estimates["bar"][0]),
            "num_gradients": float(r.num_gradients),
            "tune_gradients": float(tuning.num_gradients),
            "wall_s": wall,
            "tune_s": tune_s,
        }

    one(args.first_seed + 1000)  # warm-up: compile, not timed
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        print(json.dumps(one(seed)), flush=True)


if __name__ == "__main__":
    main()
