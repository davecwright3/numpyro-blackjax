"""Non-centred eight schools with ChEES.

ChEES runs 1024 chains in 64 superchains. With only 50 draws per chain, ordinary
R-hat is a weak check, so the script also computes nested R-hat with ArviZ.

Run with `pixi run python examples/chees_eight_schools.py`.
"""

import time
import warnings

import arviz as az
import jax
import numpy as np
import numpyro
import numpyro.distributions as dist

from numpyro_blackjax_samplers import ChEES

jax.config.update("jax_enable_x64", True)

Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def eight_schools(sigma, y=None):
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    tau = numpyro.sample("tau", dist.HalfCauchy(5.0))
    with numpyro.plate("school", len(sigma)):
        theta_raw = numpyro.sample("theta_raw", dist.Normal(0.0, 1.0))
        theta = numpyro.deterministic("theta", mu + tau * theta_raw)
        numpyro.sample("y", dist.Normal(theta, sigma), obs=y)


start = time.perf_counter()
sampler = ChEES(
    eight_schools, num_chains=1024, superchains=64, num_warmup=500, num_samples=50
)
result = sampler.run(jax.random.key(0), SIGMA, y=Y)
result.print_summary(sites=["mu", "tau", "theta_raw"])
# Long NUTS runs give posterior means of about 4.4 for mu and 3.6 for tau.
print("step size", float(result.parameters["step_size"]))

# Nested R-hat needs the draws grouped by chain and each chain's superchain.
# ArviZ warns when there are more chains than draws. Here that is intended.
warnings.filterwarnings("ignore", message="Found chain dimension")
draws = result.get_samples(group_by_chain=True)
draws = {k: np.asarray(draws[k]) for k in ("mu", "tau", "theta_raw")}
rhat = az.rhat_nested(draws, superchain_ids=list(result.superchain_ids))
worst = max(float(np.max(np.asarray(v))) for v in rhat.values())
print(f"largest nested R-hat: {worst:.4f} (below 1.01 means converged)")
print(f"took {time.perf_counter() - start:.1f} s")
