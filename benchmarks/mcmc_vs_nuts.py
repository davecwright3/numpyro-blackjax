"""ChEES, and optionally MEADS, AdjustedMCLMC and LAPS, against NumPyro NUTS on four posteriors.

Each row reports, per sampler, target and seed:

- the minimum effective sample size over all constrained parameters, from
  numpyro.diagnostics.effective_sample_size over chains and draws;
- sampling-phase gradient evaluations per effective sample;
- wall time, compilation included;
- the largest difference of posterior means from NUTS, in units of the NUTS
  posterior standard deviation.

LAPS returns one draw per chain, so it has no chain-based ESS. Its row puts
gradients per chain in the grads/ESS column. That equals gradients per
effective sample if the draws are close to independent. To check that, the
row also reports the largest deviation of the LAPS standard deviations from
the NUTS ones.

    pixi run python benchmarks/mcmc_vs_nuts.py [--targets ...] [--chees-chains 64]
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS

from numpyro_blackjax_samplers import LAPS, MEADS, AdjustedMCLMC, ChEES

jax.config.update("jax_enable_x64", True)


# ---- targets -----------------------------------------------------------------


def correlated_gaussian():
    scales = jnp.array([0.05, 0.3, 1.0, 3.0, 10.0])
    corr = jnp.eye(5).at[0, 1].set(0.9).at[1, 0].set(0.9).at[3, 4].set(-0.9).at[4, 3].set(-0.9)
    x = numpyro.sample("x", dist.Normal(0.0, 100.0).expand([5]).to_event(1))
    numpyro.factor("target", dist.MultivariateNormal(jnp.zeros(5), corr * jnp.outer(scales, scales)).log_prob(x))


SCHOOLS_Y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
SCHOOLS_SIGMA = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def eight_schools():
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    tau = numpyro.sample("tau", dist.HalfCauchy(5.0))
    with numpyro.plate("J", 8):
        theta_tilde = numpyro.sample("theta_tilde", dist.Normal(0.0, 1.0))
        numpyro.sample("y", dist.Normal(mu + tau * theta_tilde, SCHOOLS_SIGMA), obs=SCHOOLS_Y)


def _logistic_data(n=2000, d=25, seed=0):
    rng = np.random.default_rng(seed)
    cov = 0.5 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    X = rng.multivariate_normal(np.zeros(d), cov, size=n)
    beta = rng.normal(0, 1, d) * (rng.uniform(size=d) < 0.4)
    y = rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ beta - 0.5)))
    return jnp.asarray(X), jnp.asarray(y.astype(float))


LOGISTIC_X, LOGISTIC_Y = _logistic_data()


def logistic_regression():
    alpha = numpyro.sample("alpha", dist.Normal(0.0, 5.0))
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([LOGISTIC_X.shape[1]]).to_event(1))
    numpyro.sample("y", dist.Bernoulli(logits=alpha + LOGISTIC_X @ beta), obs=LOGISTIC_Y)


def _hier_data(groups=200, per_group=20, seed=1):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), per_group)
    a = 1.0 + 0.7 * rng.normal(size=groups)
    x = rng.normal(size=g.size)
    y = a[g] + 0.5 * x + 0.8 * rng.normal(size=g.size)
    return jnp.asarray(g), jnp.asarray(x), jnp.asarray(y)


HIER_G, HIER_X, HIER_Y = _hier_data()


def hierarchical_regression():
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    tau = numpyro.sample("tau", dist.HalfNormal(2.0))
    b = numpyro.sample("b", dist.Normal(0.0, 2.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    with numpyro.plate("groups", 200):
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
    numpyro.sample("y", dist.Normal(mu + tau * z[HIER_G] + b * HIER_X, sigma), obs=HIER_Y)


TARGETS = {
    "gaussian-5d-corr": correlated_gaussian,
    "eight-schools-nc": eight_schools,
    "logistic-25d": logistic_regression,
    "hier-regression-204d": hierarchical_regression,
}


# ---- measurement -------------------------------------------------------------


def min_ess(samples_by_chain):
    return min(
        float(np.min(effective_sample_size(np.asarray(v)))) for v in samples_by_chain.values()
    )


def run_nuts(model, key, chains, warmup, samples):
    mcmc = MCMC(NUTS(model), num_warmup=warmup, num_samples=samples, num_chains=chains,
                chain_method="sequential", progress_bar=False)
    t = time.perf_counter()
    mcmc.run(key, extra_fields=("num_steps",))
    jax.block_until_ready(mcmc.get_samples())
    seconds = time.perf_counter() - t
    grads = float(np.sum(mcmc.get_extra_fields()["num_steps"]))
    return mcmc.get_samples(group_by_chain=True), grads, seconds


def run_ours(sampler, model, key):
    t = time.perf_counter()
    result = sampler(model).run(key)
    jax.block_until_ready(result.positions)
    seconds = time.perf_counter() - t
    samples = result.get_samples(group_by_chain=True)
    samples = {k: v for k, v in samples.items()}
    return samples, float(result.num_integration_steps.sum()), seconds, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="*", default=list(TARGETS))
    p.add_argument("--chees-chains", type=int, default=64)
    p.add_argument("--meads", action="store_true", help="also run MEADS")
    p.add_argument("--amclmc", action="store_true", help="also run AdjustedMCLMC")
    p.add_argument("--laps", action="store_true", help="also run LAPS")
    p.add_argument("--laps-chains", type=int, default=512)
    p.add_argument("--seeds", type=int, default=2)
    a = p.parse_args()
    print(f"device {jax.devices()[0].platform}")
    print(f"{'target':22s} {'sampler':10s} {'min ESS':>8s} {'grads/ESS':>10s} {'seconds':>8s} "
          f"{'ESS/s':>8s} {'max|dmean|/sd':>14s}  notes")
    for name in a.targets:
        model = TARGETS[name]
        for seed in range(a.seeds):
            key = jax.random.key(seed)
            nuts, g, s = run_nuts(model, key, chains=4, warmup=1000, samples=1000)
            ess = min_ess(nuts)
            sites = [k for k in nuts]
            ref_mean = {k: np.asarray(v).reshape((-1,) + v.shape[2:]).mean(0) for k, v in nuts.items()}
            ref_sd = {k: np.asarray(v).reshape((-1,) + v.shape[2:]).std(0) for k, v in nuts.items()}
            print(f"{name:22s} {'NUTS x4':10s} {ess:8.0f} {g / ess:10.1f} {s:8.1f} {ess / s:8.0f} {'-':>14s}", flush=True)
            samplers = {
                f"ChEES x{a.chees_chains}": lambda m: ChEES(m, num_chains=a.chees_chains, num_warmup=1000, num_samples=1000),
            }
            if a.meads:
                samplers[f"MEADS x{a.chees_chains}"] = lambda m: MEADS(
                    m, num_chains=a.chees_chains, num_warmup=1000, num_samples=500, thinning=8)
            if a.amclmc:
                samplers[f"AMCLMC x{a.chees_chains}"] = lambda m: AdjustedMCLMC(
                    m, num_chains=a.chees_chains, num_warmup=1000, num_samples=1000)
            for label, sampler in samplers.items():
                samples, g, s, result = run_ours(sampler, model, key)
                ess = min_ess({k: samples[k] for k in sites})
                diff = max(
                    float(np.max(np.abs(np.asarray(samples[k]).reshape((-1,) + samples[k].shape[2:]).mean(0) - ref_mean[k]) / ref_sd[k]))
                    for k in sites
                )
                notes = f"acc {float(result.acceptance_rate.mean()):.2f}, div {int(result.num_divergent)}"
                if "num_leapfrog_steps" in result.parameters:
                    notes += f", L {float(result.parameters['num_leapfrog_steps']):.1f}"
                print(f"{name:22s} {label:10s} {ess:8.0f} {g / ess:10.1f} {s:8.1f} {ess / s:8.0f} {diff:14.3f}  {notes}", flush=True)
            if a.laps:
                t = time.perf_counter()
                result = LAPS(model, num_chains=a.laps_chains, num_burn_in=1000, num_gradients=2000).run(key)
                samples = result.get_samples()
                jax.block_until_ready(samples)
                s = time.perf_counter() - t
                n = result.num_chains
                diff = max(float(np.max(np.abs(np.asarray(samples[k]).mean(0) - ref_mean[k]) / ref_sd[k])) for k in sites)
                sd_dev = max(float(np.max(np.abs(np.asarray(samples[k]).std(0) / ref_sd[k] - 1))) for k in sites)
                p_ = result.parameters
                notes = (f"draws=chains; max|sd/sd_NUTS-1| {sd_dev:.3f}; burn-in {p_['burn_in_steps']}, "
                         f"step {p_['step_size']:.3g}, 1/sqrt(N) {1 / np.sqrt(n):.3f}")
                print(f"{name:22s} {'LAPS x' + str(n):10s} {n:8d} {result.num_gradients:10.1f} {s:8.1f} {n / s:8.0f} {diff:14.3f}  {notes}", flush=True)


if __name__ == "__main__":
    main()
