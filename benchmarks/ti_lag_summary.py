"""Summarize a benchmarks/ti_lag.py or ti_neyman.py run: bias, spread and z per configuration.

An optional second argument replaces the truth recorded in the run.

pixi run python benchmarks/ti_lag_summary.py benchmarks/results/<run>/output.txt
"""

import json
import math
import sys
from collections import defaultdict


def main(path, truth_override=None):
    rows, truth = [], None
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        if not line.startswith("{"):
            continue
        rec = json.loads(line)
        if "truth" in rec:
            truth = rec["truth"]
        else:
            rows.append(rec)
    if truth_override is not None:
        truth = truth_override
    groups = defaultdict(list)
    for r in rows:
        if "method" in r:
            key = (f"{r['method']}<{r['first']}", r["rungs"], 1.0)
        else:
            key = (r.get("ladder", "linear"), r["rungs"], r["scale"])
        groups[key].append(r)
    print(f"truth {truth:.3f}; seeds per row {len(next(iter(groups.values())))}")
    head = "ladder         rungs scale grads/ch  gap   "
    names = tuple(n for n in ("ti", "ss", "ais", "bar") if n in rows[0])
    print(
        head
        + "".join(f"{n + ' bias+-se':>16} {'sd':>6} {'err':>6} {'z':>6}" for n in names)
    )
    for key in sorted(groups):
        g = groups[key]
        k = len(g)
        grads = sum(r["sweep_grads_per_chain"] for r in g) / k
        gap = sum(r["gap"] for r in g) / k
        line = f"{key[0]:14} {key[1]:5d} {key[2]:5g} {grads:8.0f} {gap:6.1f}"
        for n in names:
            vals = [r[n] - truth for r in g]
            mean = sum(vals) / k
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (k - 1))
            errs = [r.get(n + "_err") for r in g]
            if errs[0] is None:
                line += (
                    f" {mean:8.2f}+-{sd / math.sqrt(k):5.2f} {sd:6.2f} {'':>6} {'':>6}"
                )
            else:
                err = sum(errs) / k
                z = sum(v / e for v, e in zip(vals, errs, strict=True)) / k
                line += f" {mean:8.2f}+-{sd / math.sqrt(k):5.2f} {sd:6.2f} {err:6.2f} {z:6.2f}"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
