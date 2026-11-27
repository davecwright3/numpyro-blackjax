"""Re-analysis of stored ti_batches.py traces: which error variant is calibrated?

    pixi run python benchmarks/ti_batches_reanalysis.py TRACE_DIR [TRACE_DIR ...]

Question note: devnotes/experiments/2026-11-27-ti-batches-error.md (private notes).
Reads the seed<k>_<ladder>.npz files that ti_batches.py --out writes (betas and the
Delta trace, shape (2 directions, chains, rungs)); runs no sampling. For each ladder,
direction and error variant, prints the calibration ratio: the sd over seeds of the
direction's TI sum divided by the RMS of the variant's error, with a 95% bootstrap
interval over seeds. Variant "rungs10_line" is batches_error as shipped.
"""

import argparse
import collections
import pathlib
import re

import jax
import numpy as np

from numpyro_blackjax.ti.estimators import (
    batches_error,
    integrated_autocorrelation_time,
    trapezoid_weights,
)

jax.config.update("jax_enable_x64", True)
BOOTSTRAP = 4000


def groups_equal_rungs(b, k):
    return np.array_split(np.arange(b.size), k)


def groups_equal_span(b, k):
    """Runs of consecutive rungs covering equal ranges of beta."""
    edges = np.searchsorted(b, np.linspace(0.0, 1.0, k + 1)[1:-1])
    return [g for g in np.split(np.arange(b.size), edges) if g.size > 0]


def variant_error(b, d, groups, degree):
    """batches_error with given groups and polynomial detrend degree in beta."""
    w2 = np.asarray(trapezoid_weights(b)) ** 2
    variance = 0.0
    for idx in groups:
        x = d[:, idx]
        design = np.stack([b[idx] ** p for p in range(degree + 1)], axis=1)
        coef, *_ = np.linalg.lstsq(
            np.tile(design, (x.shape[0], 1)), x.reshape(-1), rcond=None
        )
        residuals = x - design @ coef
        sigma2 = float(np.sum(residuals**2)) / max(residuals.size - degree - 1, 1)
        tau = integrated_autocorrelation_time(residuals)
        variance += float(np.sum(w2[idx])) * sigma2 * tau
    return np.sqrt(variance / d.shape[0])


VARIANTS = {
    **{f"rungs{k}_line": (groups_equal_rungs, k, 1) for k in (2, 5, 10, 20, 40)},
    **{f"span{k}_line": (groups_equal_span, k, 1) for k in (5, 10, 20)},
    "rungs10_quad": (groups_equal_rungs, 10, 2),
    "span10_quad": (groups_equal_span, 10, 2),
}


def ratio(values, errors, rng):
    values, errors = np.asarray(values), np.asarray(errors)
    point = np.std(values, ddof=1) / np.sqrt(np.mean(errors**2))
    idx = rng.integers(0, values.size, (BOOTSTRAP, values.size))
    boot = np.std(values[idx], axis=1, ddof=1) / np.sqrt(np.mean(errors[idx] ** 2, 1))
    return point, *np.quantile(boot, [0.025, 0.975])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", type=pathlib.Path, nargs="+")
    args = p.parse_args()
    rng = np.random.default_rng(0)
    for directory in args.dirs:
        rows = collections.defaultdict(lambda: collections.defaultdict(list))
        check = []
        for path in sorted(directory.glob("seed*_*.npz")):
            ladder = re.fullmatch(r"seed\d+_(\w+)\.npz", path.name).group(1)
            data = np.load(path)
            b, delta = data["betas"], data["delta"]
            w = np.asarray(trapezoid_weights(b))
            errs = {}
            for name, (grouping, k, degree) in VARIANTS.items():
                groups = grouping(b, k)
                errs[name] = [
                    variant_error(b, delta[s], groups, degree) for s in (0, 1)
                ]
                for s, direction in enumerate(("up", "down")):
                    rows[(ladder, direction)][name].append(errs[name][s])
                e_ti = 0.5 * np.hypot(*errs[name])
                rows[(ladder, "ti")][name].append(e_ti)
            sums = [float(np.mean(delta[s] @ w)) for s in (0, 1)]
            rows[(ladder, "up")]["value"].append(sums[0])
            rows[(ladder, "down")]["value"].append(sums[1])
            rows[(ladder, "ti")]["value"].append(0.5 * (sums[0] + sums[1]))
            check.append(
                abs(errs["rungs10_line"][0] - float(batches_error(b, delta[0], 10)))
            )
        print(f"# {directory}  (max |rungs10_line - batches_error| = {max(check):.1e})")
        print("ladder direction variant ratio lo95 hi95 rms_error")
        for (ladder, direction), cols in sorted(rows.items()):
            for name in VARIANTS:
                r, lo, hi = ratio(cols["value"], cols[name], rng)
                rms = np.sqrt(np.mean(np.square(cols[name])))
                print(
                    f"{ladder} {direction} {name} {r:.2f} {lo:.2f} {hi:.2f} {rms:.2f}"
                )


if __name__ == "__main__":
    main()
