"""Tempered SMC on a two-mode Gaussian mixture posterior.

The prior is N(0, 5^2) in 4 dimensions. The likelihood is a mixture of two narrow
Gaussians 8 apart, so the posterior has two modes with weights 0.75 and 0.25.
HMC chains (ChEES here) stay in the mode they first reach, so their pooled mode
weights follow the starting points, not the posterior. TemperedSMC with the global
move (on by default up to 32 dimensions) moves particles between modes. It recovers
the weights and the log evidence, which the script compares with analytic values.

Run with `pixi run python examples/smc_mixture.py`.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import logsumexp

from numpyro_blackjax_samplers import ChEES, TemperedSMC

jax.config.update("jax_enable_x64", True)

DIM, PRIOR_SD, SIGMA = 4, 5.0, 0.3
MEANS = np.stack([np.full(DIM, 2.0), np.full(DIM, -2.0)])  # 8 apart
WEIGHTS = np.array([0.75, 0.25])  # likelihood weights; the modes are symmetric


def model():
    x = numpyro.sample("x", dist.Normal(0.0, PRIOR_SD).expand([DIM]).to_event(1))
    log_comp = dist.Normal(MEANS, SIGMA).log_prob(x).sum(-1) + np.log(WEIGHTS)
    numpyro.factor("likelihood", logsumexp(log_comp))


# Each mode contributes w_k N(mu_k; 0, (s0^2 + sigma^2) I) to the evidence.
marginal = dist.Normal(0.0, np.sqrt(PRIOR_SD**2 + SIGMA**2))
log_parts = np.log(WEIGHTS) + np.asarray(marginal.log_prob(MEANS).sum(-1))
exact_log_Z = float(logsumexp(log_parts))
exact_weight = float(np.exp(log_parts[0] - exact_log_Z))


def weight_of_first_mode(x, axis=None):
    """Share of draws in the mode at +2. The modes split at x.sum() = 0."""
    return np.asarray(jnp.mean(x.sum(-1) > 0, axis=axis))


start = time.perf_counter()
mcmc = ChEES(model, num_chains=64, num_warmup=300, num_samples=200, init="prior")
x = mcmc.run(jax.random.key(0)).get_samples(group_by_chain=True)["x"]
per_chain = weight_of_first_mode(x, axis=1)
mixed = np.sum((per_chain > 0) & (per_chain < 1))
print(
    f"ChEES, 64 chains: {np.sum(per_chain == 1)} only in mode 1, "
    f"{np.sum(per_chain == 0)} only in mode 2, {mixed} in both"
)
print(f"ChEES weight of mode 1: {weight_of_first_mode(x):.3f}")

smc = TemperedSMC(model, num_particles=2000, num_independent_runs=4)
result = smc.run(jax.random.key(1))
weights = [weight_of_first_mode(result.get_samples(run=i)["x"]) for i in range(4)]
print(f"SMC weight of mode 1, 4 runs: {np.round(np.array(weights), 3)}")
print(f"exact weight of mode 1: {exact_weight:.3f}")
print(f"SMC log Z: {float(result.log_Z_mean):.3f} +- {float(result.log_Z_std):.3f}")
print(f"exact log Z: {exact_log_Z:.3f}")
print(f"took {time.perf_counter() - start:.1f} s")
