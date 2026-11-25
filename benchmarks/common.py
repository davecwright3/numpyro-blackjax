"""Helpers shared by the Gaussian-mixture benchmarks. They are not package code.

Run the benchmarks from the repository root, for example
``pixi run python benchmarks/metrics.py``.
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import numpy as np  # noqa: E402
from mixtures import Mixture  # noqa: E402

TARGETS = {
    "2d-equal": dict(dim=2, posterior_weights=[0.5, 0.5]),
    "2d-80/20": dict(dim=2, posterior_weights=[0.8, 0.2]),
    "10d-equal": dict(dim=10, posterior_weights=[0.5, 0.5]),
    "10d-80/20": dict(dim=10, posterior_weights=[0.8, 0.2]),
    "2d-widths": dict(dim=2, posterior_weights=[0.5, 0.5], sigmas=[0.2, 0.6]),
    "10d-widths": dict(dim=10, posterior_weights=[0.5, 0.5], sigmas=[0.2, 0.3]),
    # Tempering is expected to fail on this target. At intermediate
    # temperatures the narrow mode holds about 3**(-10 (1 - lambda)) of the mass
    # and loses all its particles.
    "10d-widths-3x": dict(dim=10, posterior_weights=[0.5, 0.5], sigmas=[0.2, 0.6]),
}


def target(name):
    return Mixture.make(**TARGETS[name])


def summarise(mixture, x, log_Z, num_grad=None):
    """Errors of mode weight and log Z over R runs.

    ``x`` holds the final particles, shape (R, N, d), and ``log_Z`` has shape (R,).
    """
    x = np.asarray(x)
    fractions = np.asarray(mixture.mode_fractions(x))[:, 0]
    w = mixture.posterior_weights[0]
    n = x.shape[1]
    err = fractions - w
    lz = np.asarray(log_Z) - mixture.log_Z
    out = dict(
        w_bias=err.mean(),
        w_rms=np.sqrt(np.mean(err**2)),
        w_rms_iid=np.sqrt(w * (1 - w) / n),
        lz_bias=lz.mean(),
        lz_se=lz.std(ddof=1) / np.sqrt(len(lz)),
        lz_sd=lz.std(ddof=1),
    )
    if num_grad is not None:
        out["grads"] = float(np.mean(num_grad))
    return out


def fmt(row):
    parts = [
        f"w err {row['w_bias']:+.3f} rms {row['w_rms']:.3f} (iid {row['w_rms_iid']:.3f})",
        f"logZ err {row['lz_bias']:+.3f}+-{row['lz_se']:.3f} sd {row['lz_sd']:.3f}",
    ]
    if "grads" in row:
        parts.append(f"grads/particle {row['grads']:.0f}")
    if "steps" in row:
        parts.append(f"steps {row['steps']:.1f}")
    return " | ".join(parts)
