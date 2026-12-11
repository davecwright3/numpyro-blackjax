"""Sweeps of the toy model at the paper's rung counts, saving Delta traces.

    pixi run python benchmarks/ti_paper_rungs.py --rungs 100000 --seeds 32 --out DIR

Question note: devnotes/experiments/2026-11-27-ti-batches-error.md (private notes),
section "the paper's rung counts on the toy model". Adapted from ti_batches.py at commit
c1caba2, which imported error functions since removed. The tuning and a 250-rung linear
first round come from --fixed once; for each seed, sweeps a linear ladder and the Neyman
ladder built from the first round, both with --rungs rungs, and saves
DIR/seed<k>_<ladder>.npz (betas, Delta trace of shape (2, chains, rungs)) when --out is
given. Prints one JSON line per sweep, with each direction's sum and the paper's error
(ti_paper_error_reanalysis.paper_error) for groups of 100, 1000 and 10^4 rungs, and the
longest run of consecutive rungs with acceptance below 0.1 (a frozen chain).
"""

import argparse
import json
import pathlib
import time

import jax
import numpy as np
from ti_neyman import target

from ti_paper_error_reanalysis import paper_error

from numpyro_blackjax import ladder_linear, neyman_ladder

jax.config.update("jax_enable_x64", True)


def longest_low(acceptance, threshold=0.1):
    """Longest run of consecutive rungs (last axis) below threshold, over rows."""
    rows = np.reshape(acceptance, (-1, np.shape(acceptance)[-1])) < threshold
    best = 0
    for row in rows:
        run = 0
        for low in row:
            run = run + 1 if low else 0
            best = max(best, run)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rungs", type=int, default=100_000)
    p.add_argument("--first", type=int, default=250)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--first-seed", type=int, default=32)
    p.add_argument("--num-chains", type=int, default=2)
    p.add_argument("--fixed", type=int, default=1)
    p.add_argument("--target", default="toy", choices=["gaussian", "toy"])
    p.add_argument("--out", type=pathlib.Path, default=None)
    args = p.parse_args()

    sampler, model_args, init, truth = target(
        args.target, args.num_chains, store_trace=True
    )
    print(json.dumps({"truth": truth, "args": {**vars(args), "out": str(args.out)}}))
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)

    tune_key, run_key = jax.random.split(jax.random.key(args.fixed))
    tuning = sampler(ladder_linear(args.rungs)).tune(tune_key, *model_args, init=init)
    first = sampler(ladder_linear(args.first)).run(
        jax.random.fold_in(run_key, 1), *model_args, tuning=tuning
    )
    ladders = {
        "linear": ladder_linear(args.rungs),
        "neyman": neyman_ladder(first, args.rungs),
    }
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        key = jax.random.split(jax.random.key(seed))[1]
        for name, ladder in ladders.items():
            t0 = time.perf_counter()
            r = sampler(ladder).run(jax.random.fold_in(key, 2), *model_args, tuning=tuning)
            betas = np.asarray(r.betas, dtype=float)
            delta = np.asarray(r.trace["delta"], dtype=float)
            sums = np.asarray(r.ti_sums)
            if args.out is not None:
                np.savez(args.out / f"seed{seed}_{name}.npz", betas=betas, delta=delta)
            errors = {
                f"err_g{g}": [paper_error(betas, delta[d], g) for d in (0, 1)]
                for g in (100, 1000, 10_000)
            }
            ten = -(-betas.size // 10)  # 10 groups of equal rung count
            errors["err_k10"] = [paper_error(betas, delta[d], ten) for d in (0, 1)]
            row = {
                "seed": seed,
                "ladder": name,
                "ti": float(r.estimates["ti"][0]),
                "ti_up": float(sums[0].mean()),
                "ti_down": float(sums[1].mean()),
                "gap": float(r.gap[0]),
                **errors,
                "acceptance_shape": list(np.shape(r.acceptance_rate)),
                "longest_low_acceptance": longest_low(np.asarray(r.acceptance_rate)),
                "wall_s": time.perf_counter() - t0,
            }
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
