"""Nested sampling and tempered SMC on a model with an exact evidence.

The model has a 3-dimensional mean with a N(0, 2^2) prior and 10 observations
with unit noise in each dimension. The evidence is a Gaussian marginal, and the
posterior is Gaussian. NestedSampling and TemperedSMC give two independent
estimates of log Z, which the script compares with the exact value.

Run with `pixi run python examples/nested_sampling.py`.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from numpyro_blackjax_samplers import NestedSampling, TemperedSMC

jax.config.update("jax_enable_x64", True)

PRIOR_SD, N, DIM = 2.0, 10, 3
Y = np.random.default_rng(0).normal(loc=[1.0, -0.5, 0.0], size=(N, DIM))


def model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, PRIOR_SD).expand([DIM]).to_event(1))
    numpyro.sample("y", dist.Normal(mu, 1.0).to_event(1), obs=y)


# Each column of y is N(0, I + PRIOR_SD^2 J), with J the matrix of ones.
marginal = dist.MultivariateNormal(jnp.zeros(N), jnp.eye(N) + PRIOR_SD**2)
exact_log_Z = float(marginal.log_prob(Y.T).sum())
post_var = 1.0 / (1.0 / PRIOR_SD**2 + N)
exact_mean = post_var * Y.sum(0)

start = time.perf_counter()
ns = NestedSampling(model, num_live=1000).run(jax.random.key(0), Y)
ns.print_summary()
smc = TemperedSMC(model, num_particles=2000, num_independent_runs=4)
smc_result = smc.run(jax.random.key(1), Y)

print(f"exact log Z:  {exact_log_Z:.3f}")
print(f"nested:       {float(ns.log_Z):.3f} +- {float(ns.log_Z_err):.3f}")
print(
    f"tempered SMC: {float(smc_result.log_Z_mean):.3f} "
    f"+- {float(smc_result.log_Z_std):.3f} (scatter over 4 runs)"
)
mu = ns.get_samples(jax.random.key(2), 4000)["mu"]
print(f"exact posterior mean {np.round(exact_mean, 3)}, sd {np.sqrt(post_var):.3f}")
print(
    f"nested posterior mean {np.round(np.asarray(mu.mean(0)), 3)}, "
    f"sd {np.round(np.asarray(mu.std(0)), 3)}"
)
print(f"took {time.perf_counter() - start:.1f} s")
