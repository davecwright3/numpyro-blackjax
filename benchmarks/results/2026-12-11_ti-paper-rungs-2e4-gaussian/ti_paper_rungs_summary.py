"""Calibration table from ti_paper_rungs.py output (JSON lines); reads stored output only.

    pixi run python benchmarks/ti_paper_rungs_summary.py OUTPUT.txt [OUTPUT.txt ...]

For each ladder and variant: ti bias against the truth with its standard error, mean gap,
and the ratio sd over seeds / RMS error (1 = calibrated) with a 95% bootstrap interval,
for ti (the mean of the directions; its error is half the root sum of squares) and
each direction. Also the longest run of low-acceptance rungs seen.
"""

import collections
import json
import sys

import numpy as np

BOOTSTRAP = 4000


def ratio(values, errors, rng):
    values, errors = np.asarray(values), np.asarray(errors)
    point = np.std(values, ddof=1) / np.sqrt(np.mean(errors**2))
    idx = rng.integers(0, values.size, (BOOTSTRAP, values.size))
    boot = np.std(values[idx], axis=1, ddof=1) / np.sqrt(np.mean(errors[idx] ** 2, 1))
    return point, *np.quantile(boot, [0.025, 0.975])


def main():
    rng = np.random.default_rng(0)
    for path in sys.argv[1:]:
        lines = [json.loads(s) for s in open(path) if s.startswith("{")]
        head, rows = lines[0], lines[1:]
        truth = head["truth"]
        print(f"# {path}  rungs={head['args']['rungs']}  truth={truth:.4f}")
        by = collections.defaultdict(list)
        for r in rows:
            by[r["ladder"]].append(r)
        for ladder, rs in by.items():
            ti = np.array([r["ti"] for r in rs])
            gap = np.array([r["gap"] for r in rs])
            low = max(r["longest_low_acceptance"] for r in rs)
            print(
                f"{ladder}: n={len(rs)} ti bias {ti.mean() - truth:+.4f} +- "
                f"{ti.std(ddof=1) / np.sqrt(ti.size):.4f}, sd {ti.std(ddof=1):.4f}, "
                f"mean gap {gap.mean():+.4f}, longest low-acceptance run {low}"
            )
            for g in (100, 1000, 10_000, "k10"):
                key = f"err_{g}" if g == "k10" else f"err_g{g}"
                if key not in rs[0]:
                    continue
                e = np.array([r[key] for r in rs])
                cols = {
                    "ti": (ti, 0.5 * np.hypot(e[:, 0], e[:, 1])),
                    "up": (np.array([r["ti_up"] for r in rs]), e[:, 0]),
                    "down": (np.array([r["ti_down"] for r in rs]), e[:, 1]),
                }
                text = "  ".join(
                    "{} {:.2f} [{:.2f}, {:.2f}] rms {:.4f}".format(
                        k, *ratio(v, err, rng), np.sqrt(np.mean(err**2))
                    )
                    for k, (v, err) in cols.items()
                )
                print(f"  paper_{g if g == 'k10' else 'g' + str(g)}: {text}")


if __name__ == "__main__":
    main()
