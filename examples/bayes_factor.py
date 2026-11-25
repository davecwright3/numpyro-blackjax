"""A Bayes factor by tempering from one model to another.

Two nested linear regressions with known noise: y = a + b x + noise against the
model with b = 0. Both models must have the same latent sites, so the null model
keeps b with its prior and leaves it out of the likelihood. TemperedSMC first
samples the null model. A second run starts from those particles and tempers to
the full model, so its log Z is the log Bayes factor. The priors are Gaussian, so
the evidences are exact Gaussian marginals. The script also takes the difference
of two separate evidences, which has more scatter between runs.

Run with `pixi run python examples/bayes_factor.py`.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from numpyro_blackjax_samplers import TemperedSMC

jax.config.update("jax_enable_x64", True)

NOISE, PRIOR_SD, RUNS = 0.5, 1.0, 8
X = np.linspace(-1.0, 1.0, 200)
Y = 0.3 + 0.25 * X + NOISE * np.random.default_rng(0).normal(size=X.size)


def full(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, PRIOR_SD))
    b = numpyro.sample("b", dist.Normal(0.0, PRIOR_SD))
    numpyro.sample("y", dist.Normal(a + b * x, NOISE), obs=y)


def null(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, PRIOR_SD))
    numpyro.sample("b", dist.Normal(0.0, PRIOR_SD))  # prior only
    numpyro.sample("y", dist.Normal(a, NOISE), obs=y)


def exact_log_evidence(design):
    """y ~ N(0, NOISE^2 I + PRIOR_SD^2 A A^T) for the design matrix A."""
    cov = NOISE**2 * np.eye(X.size) + PRIOR_SD**2 * design @ design.T
    return float(dist.MultivariateNormal(jnp.zeros(X.size), cov).log_prob(Y))


ones = np.ones((X.size, 1))
exact = exact_log_evidence(np.hstack([ones, X[:, None]])) - exact_log_evidence(ones)

start = time.perf_counter()
kwargs = {"num_particles": 1000, "num_independent_runs": RUNS}
null_run = TemperedSMC(null, **kwargs).run(jax.random.key(0), X, Y)
path = TemperedSMC(full, reference=null, init=null_run, **kwargs)
log_bf = np.asarray(path.run(jax.random.key(1), X, Y).log_Z)
full_run = TemperedSMC(full, **kwargs).run(jax.random.key(2), X, Y)
difference = np.asarray(full_run.log_Z) - np.asarray(null_run.log_Z)

print(f"exact log Bayes factor:        {exact:.3f}")
for label, value in [
    ("tempered from null to full", log_bf),
    ("difference of evidences", difference),
]:
    scatter = value.std(ddof=1)
    print(f"{label:30s} {value.mean():.3f}, scatter over {RUNS} runs {scatter:.3f}")
print(f"took {time.perf_counter() - start:.1f} s")
