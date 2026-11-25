"""How far NestedSampling scales with dimension, on a Gaussian with known evidence.

The prior is N(0, 3^2) in each coordinate and the likelihood N(y | x, diag(s^2))
with widths s spread log-uniformly over [0.5, 2] and data y = 1. Prior and
posterior are both Gaussian, so log Z and the posterior moments are exact.
The information H grows linearly with the dimension, about 0.77 nats per
coordinate here.

For each dimension the script reports, over --runs seeds: the log Z error and
its scatter, the mean reported log_Z_err, the largest error of the posterior
means in units of the posterior sd (from the weighted points), the largest
relative error of the posterior sds, the steps, the likelihood evaluations
and the wall time per run. It stops after the first dimension whose runs
take longer than --max-seconds each.

    python benchmarks/nested_dimension.py --dims 2 5 10 20 50 100 200
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from numpyro_blackjax_samplers import NestedSampling

PRIOR_SD = 3.0

p = argparse.ArgumentParser()
p.add_argument("--dims", type=int, nargs="*", default=[2, 5, 10, 20, 50, 100, 200, 400])
p.add_argument("--runs", type=int, default=3)
p.add_argument("--live", type=int, default=1000)
p.add_argument("--delete", type=int, default=None)
p.add_argument(
    "--inner-steps", type=int, default=None, help="default: NestedSampling's"
)
p.add_argument(
    "--inner-per-dim", type=float, default=None, help="inner steps = this * dim"
)
p.add_argument("--max-seconds", type=float, default=1800.0)
p.add_argument("--f64", action="store_true")
a = p.parse_args()
if a.f64:
    jax.config.update("jax_enable_x64", True)
print(f"device {jax.devices()[0].platform}, float{'64' if a.f64 else '32'}", flush=True)


def problem(dim):
    s = jnp.exp(jnp.linspace(jnp.log(0.5), jnp.log(2.0), dim))
    y = jnp.ones(dim)

    def model():
        x = numpyro.sample("x", dist.Normal(0.0, PRIOR_SD).expand([dim]).to_event(1))
        numpyro.sample("y", dist.Normal(x, s).to_event(1), obs=y)

    log_Z = float(
        jnp.sum(jax.scipy.stats.norm.logpdf(y, 0.0, jnp.sqrt(PRIOR_SD**2 + s**2)))
    )
    var = 1.0 / (1.0 / PRIOR_SD**2 + 1.0 / s**2)
    return model, log_Z, np.asarray(var * y / s**2), np.asarray(jnp.sqrt(var))


for dim in a.dims:
    model, log_Z, mean, sd = problem(dim)
    inner = a.inner_steps
    if a.inner_per_dim is not None:
        inner = max(int(a.inner_per_dim * dim), 1)
    rows = []
    for seed in range(a.runs):
        t = time.time()
        r = NestedSampling(
            model,
            num_live=a.live,
            num_delete=a.delete,
            num_inner_steps=inner,
            max_steps=200_000,
        ).run(jax.random.key(seed))
        x, log_w = r.get_weighted_samples()
        w = np.exp(np.asarray(log_w, dtype=np.float64))
        w /= w.sum()
        x = np.asarray(x["x"], dtype=np.float64)
        m = w @ x
        v = w @ (x - m) ** 2
        rows.append(
            dict(
                err=float(r.log_Z) - log_Z,
                reported=float(r.log_Z_err),
                mean=float(np.max(np.abs(m - mean) / sd)),
                sd=float(np.max(np.abs(np.sqrt(v) / sd - 1))),
                steps=r.num_steps,
                evals=r.num_likelihood_evaluations,
                ess=float(r.ess),
                capped=r.reached_max_steps,
                seconds=time.time() - t,
            )
        )
    col = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    print(
        f"dim {dim:4d} inner {r.num_inner_steps:5d}: log Z err {col['err'].mean():+.3f} "
        f"sd {col['err'].std(ddof=1) if a.runs > 1 else float('nan'):.3f} "
        f"reported {col['reported'].mean():.3f} | max|mean err|/sd {col['mean'].mean():.3f} "
        f"max|sd ratio-1| {col['sd'].mean():.3f} | ESS {col['ess'].mean():.0f} | "
        f"steps {col['steps'].mean():.0f} | evals {col['evals'].mean():.3g} | "
        f"{col['seconds'].mean():.0f}s/run{' | HIT max_steps' if col['capped'].any() else ''}",
        flush=True,
    )
    if col["seconds"].mean() > a.max_seconds:
        print(f"stopping: runs took more than {a.max_seconds:.0f}s", flush=True)
        break
