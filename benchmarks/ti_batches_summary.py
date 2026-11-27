"""Summary table of ti_batches.py runs: bias and calibration of the reported error.

    pixi run python benchmarks/ti_batches_summary.py RUN_DIR [RUN_DIR ...]

Question note: devnotes/experiments/2026-11-27-ti-batches-error.md (private notes).
Reads each RUN_DIR/output.txt (JSON lines from ti_batches.py). Per ladder and estimate
(ti, ti_up, ti_down): bias = mean(estimate - truth) with its standard error; sd over
seeds; RMS reported error; ratio = sd / RMS error with a 95% bootstrap interval over
seeds (1 = calibrated); number of runs with |z| > 4.
"""

import argparse
import json
import pathlib

import numpy as np

BOOTSTRAP = 4000
COLUMNS = (("ti", "ti_err"), ("ti_up", "err_up"), ("ti_down", "err_down"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", type=pathlib.Path, nargs="+")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    for directory in args.dirs:
        lines = (directory / "output.txt").read_text().splitlines()
        objs = [json.loads(x) for x in lines if x.startswith("{")]
        truth = objs[0]["truth"]
        rows = [o for o in objs if "seed" in o]
        print(f"# {directory.name}  args={json.dumps(objs[0]['args'])}")
        print("ladder estimate n bias se sd rms_err ratio lo95 hi95 n_absz_gt4")
        for ladder in sorted({r["ladder"] for r in rows}):
            sel = [r for r in rows if r["ladder"] == ladder]
            for key, err_key in COLUMNS:
                v = np.array([r[key] for r in sel]) - truth
                e = np.array([r[err_key] for r in sel])
                n = v.size
                sd = np.std(v, ddof=1)
                rms = np.sqrt(np.mean(e**2))
                idx = rng.integers(0, n, (BOOTSTRAP, n))
                boot = np.std(v[idx], axis=1, ddof=1) / np.sqrt(np.mean(e[idx] ** 2, 1))
                lo, hi = np.quantile(boot, [0.025, 0.975])
                print(
                    f"{ladder} {key} {n} {v.mean():.2f} {sd / np.sqrt(n):.2f} "
                    f"{sd:.2f} {rms:.2f} {sd / rms:.2f} {lo:.2f} {hi:.2f} "
                    f"{int(np.sum(np.abs(v / e) > 4))}"
                )


if __name__ == "__main__":
    main()
