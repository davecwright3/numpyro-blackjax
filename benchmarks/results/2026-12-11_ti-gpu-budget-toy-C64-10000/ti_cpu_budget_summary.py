"""Table from ti_cpu_budget.py outputs (JSON lines); reads stored output only.

    pixi run python benchmarks/ti_cpu_budget_summary.py OUTPUT.txt [OUTPUT.txt ...]

Per configuration: bias +- SE, sd and RMSE of ti against the truth; calibration ratio
(sd over seeds / RMS reported error) with a 95% bootstrap interval; mean gap; mean wall
and tuning seconds; mean gradients; efficiency = RMSE * sqrt(mean wall seconds), lower is
better, and the same for the sweep alone (wall minus tuning).
"""

import json
import sys

import numpy as np

BOOTSTRAP = 4000


def main():
    rng = np.random.default_rng(0)
    print(
        "target setup rungs n bias se sd rmse ratio lo95 hi95 gap wall_s tune_s "
        "grads eff eff_sweep"
    )
    for path in sys.argv[1:]:
        lines = [json.loads(s) for s in open(path) if s.startswith("{")]
        head, rows = lines[0], lines[1:]
        a, truth = head["args"], head["truth"]
        ti = np.array([r["ti"] for r in rows])
        err = np.array([r["error"] for r in rows])
        wall = np.array([r["wall_s"] for r in rows])
        tune = np.array([r["tune_s"] for r in rows])
        d = ti - truth
        rmse = np.sqrt(np.mean(d**2))
        sd = ti.std(ddof=1)
        idx = rng.integers(0, ti.size, (BOOTSTRAP, ti.size))
        boot = ti[idx].std(axis=1, ddof=1) / np.sqrt(np.mean(err[idx] ** 2, axis=1))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        print(
            f"{a['target']} {a['setup']} {a['rungs']} {ti.size} {d.mean():+.4f} "
            f"{sd / np.sqrt(ti.size):.4f} {sd:.4f} {rmse:.4f} "
            f"{sd / np.sqrt(np.mean(err**2)):.2f} {lo:.2f} {hi:.2f} "
            f"{np.mean([r['gap'] for r in rows]):+.3f} {wall.mean():.2f} {tune.mean():.2f} "
            f"{np.mean([r['num_gradients'] for r in rows]):.3g} "
            f"{rmse * np.sqrt(wall.mean()):.4f} {rmse * np.sqrt((wall - tune).mean()):.4f}"
        )


if __name__ == "__main__":
    main()
