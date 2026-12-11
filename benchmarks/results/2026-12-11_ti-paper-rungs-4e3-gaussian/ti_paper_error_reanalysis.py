"""The paper's single-run TI error on stored ti_batches.py traces.

    pixi run python benchmarks/ti_paper_error_reanalysis.py TRACE_DIR [TRACE_DIR ...]

Question note: devnotes/experiments/2026-11-27-ti-batches-error.md (private notes),
section "the paper's own error recipe". Reads the seed<k>_<ladder>.npz files (betas, and
the Delta trace of shape (2 directions, chains, rungs)) written by ti_batches.py at commit
c1caba2; runs no sampling.

Malnati et al. (arXiv 2610.24354, Sec. 5.1-5.2) estimate one run's error from groups of
G consecutive rungs: the standard deviation of Delta in a group is taken as the error of
each rung in it, weighted by the rung's trapezoid weight and added in quadrature. Variant
paper_gG does that. rungs10_line is the batches_error this package shipped until
893e8e7 (10 equal-count groups, line detrend, autocorrelation factor), reimplemented
here to check the reanalysis against the stored ratios.

For each ladder, direction and variant, prints the calibration ratio: the sd over seeds
of the direction's TI sum (or of ti, their mean) divided by the RMS of the variant's
error, with a 95% bootstrap interval over seeds.
"""

import argparse
import collections
import pathlib
import re

import numpy as np

BOOTSTRAP = 4000


def trapezoid_weights(b):
    gaps = np.diff(b)
    return 0.5 * (np.concatenate([gaps, [0.0]]) + np.concatenate([[0.0], gaps]))


def integrated_autocorrelation_time(x):
    """As in numpyro_blackjax.ti.estimators at commit c1caba2."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n = x.shape[-1]
    x = x - x.mean(axis=-1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spectrum = np.fft.rfft(x, size, axis=-1)
    acov = np.fft.irfft(spectrum * np.conj(spectrum), size, axis=-1)[..., :n]
    acov = acov.mean(axis=0) / n
    if acov[0] <= 0:
        return 1.0
    rho = acov / acov[0]
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    positive = np.argmax(pairs <= 0) if np.any(pairs <= 0) else pairs.size
    pairs = np.minimum.accumulate(pairs[:positive])
    return max(1.0, -1.0 + 2.0 * float(pairs.sum()))


def shipped_error(b, d, num_groups=10):
    """batches_error as shipped at c1caba2. d has shape (chains, rungs)."""
    w2 = trapezoid_weights(b) ** 2
    variance = 0.0
    for idx in np.array_split(np.arange(b.size), num_groups):
        x = d[:, idx]
        design = np.stack([np.ones(idx.size), b[idx]], axis=1)
        coef, *_ = np.linalg.lstsq(
            np.tile(design, (x.shape[0], 1)), x.reshape(-1), rcond=None
        )
        residuals = x - design @ coef
        sigma2 = float(np.sum(residuals**2)) / max(residuals.size - 2, 1)
        tau = integrated_autocorrelation_time(residuals)
        variance += float(np.sum(w2[idx])) * sigma2 * tau
    return np.sqrt(variance / d.shape[0])


def paper_error(b, d, group_size):
    """Groups of group_size consecutive rungs (the last may be shorter, and is
    merged into the one before if under half a group); no detrend, no
    autocorrelation factor. d has shape (chains, rungs)."""
    w2 = trapezoid_weights(b) ** 2
    starts = list(range(0, b.size, group_size))
    if len(starts) > 1 and b.size - starts[-1] < group_size // 2:
        starts.pop()
    bounds = starts + [b.size]
    variance = 0.0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        sigma2 = float(np.var(d[:, lo:hi], ddof=1))
        variance += float(np.sum(w2[lo:hi])) * sigma2
    return np.sqrt(variance / d.shape[0])


VARIANTS = {
    "rungs10_line": shipped_error,
    "paper_g100": lambda b, d: paper_error(b, d, 100),
    "paper_g1000": lambda b, d: paper_error(b, d, 1000),
    "paper_g10000": lambda b, d: paper_error(b, d, 10000),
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
        num_rungs = set()
        for path in sorted(directory.glob("seed*_*.npz")):
            ladder = re.fullmatch(r"seed\d+_(\w+)\.npz", path.name).group(1)
            data = np.load(path)
            b, delta = np.asarray(data["betas"], float), np.asarray(data["delta"], float)
            num_rungs.add(b.size)
            w = trapezoid_weights(b)
            for name, fn in VARIANTS.items():
                errs = [fn(b, delta[s]) for s in (0, 1)]
                rows[(ladder, "up")][name].append(errs[0])
                rows[(ladder, "down")][name].append(errs[1])
                rows[(ladder, "ti")][name].append(0.5 * np.hypot(*errs))
            sums = [float(np.mean(delta[s] @ w)) for s in (0, 1)]
            rows[(ladder, "up")]["value"].append(sums[0])
            rows[(ladder, "down")]["value"].append(sums[1])
            rows[(ladder, "ti")]["value"].append(0.5 * (sums[0] + sums[1]))
        n_seeds = len(rows[("linear", "ti")]["value"])
        print(f"# {directory.name}  rungs={sorted(num_rungs)} seeds={n_seeds}")
        print("ladder direction variant ratio lo95 hi95 rms_error")
        for (ladder, direction), cols in sorted(rows.items()):
            for name in VARIANTS:
                r, lo, hi = ratio(cols["value"], cols[name], rng)
                rms = np.sqrt(np.mean(np.square(cols[name])))
                print(f"{ladder} {direction} {name} {r:.2f} {lo:.2f} {hi:.2f} {rms:.3f}")


if __name__ == "__main__":
    main()
