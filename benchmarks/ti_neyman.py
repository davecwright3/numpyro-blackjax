"""Does one Neyman round beat a linear ladder at equal rungs?

    pixi run python benchmarks/ti_neyman.py --first 250 1000 --second 250 1000 4000 --seeds 16

Question note: devnotes/experiments/2026-11-27-ti-neyman.md (private notes).
Target and seeding as in benchmarks/ti_lag.py: the same tuning key per seed, so the
linear rows match that run's scale-1 rows. For each seed: tune once; for each
first-round size, a linear round; from it, Neyman ladders ("groups" and "smoothed") of
each second-round size; plus a linear ladder of each second-round size as baseline.
Prints one JSON object per (seed, first, method, second).
"""

import argparse
import itertools
import json
import time

import jax
import jax.numpy as jnp
from ti_lag import data, gaussian_model, log_evidence

from numpyro_blackjax import ThermodynamicIntegration, ladder_linear, neyman_ladder

jax.config.update("jax_enable_x64", True)
DIM = 20


def record(r, tuning, num_chains):
    est = {k: (float(v[0]), float(v[1])) for k, v in r.estimates.items()}
    return {
        "ti": est["ti"][0],
        "ti_err": est["ti"][1],
        "ais": est["ais"][0],
        "ais_err": est["ais"][1],
        "bar": est["bar"][0],
        "bar_err": est["bar"][1],
        "gap": float(r.gap[0]),
        "acceptance": float(jnp.mean(r.acceptance_rate)),
        "sweep_grads_per_chain": float(r.num_gradients - tuning.num_gradients)
        / num_chains,
        "min_gap_beta": float(jnp.min(jnp.diff(r.betas))),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=int, nargs="+", default=[250, 1000])
    p.add_argument("--second", type=int, nargs="+", default=[250, 1000, 4000])
    p.add_argument("--methods", nargs="+", default=["groups", "smoothed"])
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--num-chains", type=int, default=64)
    args = p.parse_args()

    y = data(DIM)
    print(json.dumps({"truth": log_evidence(y), "args": vars(args)}), flush=True)

    def sampler(ladder):
        return ThermodynamicIntegration(
            gaussian_model, num_chains=args.num_chains, ladder=ladder
        )

    for seed in range(args.first_seed, args.first_seed + args.seeds):
        tune_key, run_key = jax.random.split(jax.random.key(seed))
        tuning = sampler(args.second[0]).tune(tune_key, y)
        second_key = jax.random.fold_in(run_key, 1)
        for n2 in args.second:
            t0 = time.perf_counter()
            r = sampler(ladder_linear(n2)).run(second_key, y, tuning=tuning)
            row = {"seed": seed, "first": 0, "method": "linear", "rungs": n2}
            row |= record(r, tuning, args.num_chains)
            print(json.dumps(row | {"wall_s": time.perf_counter() - t0}), flush=True)
        for n1 in args.first:
            first = sampler(ladder_linear(n1)).run(run_key, y, tuning=tuning)
            for method, n2 in itertools.product(args.methods, args.second):
                ladder = neyman_ladder(first, n2, method=method)
                t0 = time.perf_counter()
                r = sampler(ladder).run(second_key, y, tuning=tuning)
                row = {"seed": seed, "first": n1, "method": method, "rungs": n2}
                row |= record(r, tuning, args.num_chains)
                row["first_round_grads_per_chain"] = (
                    float(first.num_gradients - tuning.num_gradients) / args.num_chains
                )
                wall = time.perf_counter() - t0
                print(json.dumps(row | {"wall_s": wall}), flush=True)


if __name__ == "__main__":
    main()
