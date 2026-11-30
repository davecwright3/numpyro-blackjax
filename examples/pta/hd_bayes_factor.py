"""Bayes factor of Hellings-Downs correlations against CURN, with upstream Discovery.

Discovery (https://github.com/nanograv/discovery) builds the marginalised
likelihood of a pulsar-timing array. This example puts two of Discovery's
NANOGrav 15-yr likelihoods into NumPyro models and computes the log Bayes factor
between them by thermodynamic integration along a path from one model's
posterior to the other's:

- CURN: intrinsic red noise in each pulsar plus a common uncorrelated red noise
  process (``discovery.models.nanograv.makemodel_curn``);
- HD: the same with the common process correlated between pulsars by the
  Hellings-Downs curve (``discovery.models.nanograv.makemodel_hd``).

White noise is fixed at the pulsars' noise dictionaries.

The NumPyro models are written by hand. They sample every parameter from its
uniform prior in a ``sample`` site and put only the log likelihood in a
``numpyro.factor``. The evidence samplers temper that factor, so a prior term
inside it would be tempered too and the evidence would be wrong. This is the
case for ``discovery.samplers.numpyro.makemodel_transformed``: it samples a
``Normal(0, 10)`` placeholder and puts the prior's Jacobian into the factor.
Use it for posterior sampling only.

The per-pulsar red-noise parameters are sampled in a plate, as one site of
length ``num_pulsars`` each. Both models name the common process
``gw_log10_A`` and ``gw_gamma``, so they share every site and differ only in
their likelihood.

Run (Discovery's data files are not installed with it; point at a clone):

    pixi run -e discovery python examples/pta/hd_bayes_factor.py \\
        --data-dir ../discovery/data --pulsars 5

The script checks the model split, then prints the log Bayes factor from TI,
BAR and AIS (one run) and from a ``TemperedSMC`` model switch (several runs).
"""

import argparse
import os
import time
from pathlib import Path

import discovery as ds
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from discovery.models.nanograv import makemodel_curn, makemodel_hd

from numpyro_blackjax import TemperedSMC, ThermodynamicIntegration, compile_model

jax.config.update("jax_enable_x64", True)  # Discovery sets this too on import


# The NumPyro models, written by hand. Every prior is a sample site (Discovery's
# standard uniform ranges), and the factor holds only the log likelihood. They
# read `psrs`, `curn_logl` and `hd_logl`, which the script defines below.


def sample_sites():
    with numpyro.plate("pulsars", len(psrs)):
        rn_log10_A = numpyro.sample("rn_log10_A", dist.Uniform(-20.0, -11.0))
        rn_gamma = numpyro.sample("rn_gamma", dist.Uniform(0.0, 7.0))
    gw_log10_A = numpyro.sample("gw_log10_A", dist.Uniform(-18.0, -11.0))
    gw_gamma = numpyro.sample("gw_gamma", dist.Uniform(0.0, 7.0))
    return dict(
        rn_log10_A=rn_log10_A,
        rn_gamma=rn_gamma,
        gw_log10_A=gw_log10_A,
        gw_gamma=gw_gamma,
    )


def red_noise_params(sites):
    """Discovery's names for the per-pulsar red-noise parameters."""
    params = {}
    for i, psr in enumerate(psrs):
        params[f"{psr.name}_red_noise_log10_A"] = sites["rn_log10_A"][i]
        params[f"{psr.name}_red_noise_gamma"] = sites["rn_gamma"][i]
    return params


def curn_params(sites):
    return red_noise_params(sites) | {
        "crn_log10_A": sites["gw_log10_A"],
        "crn_gamma": sites["gw_gamma"],
    }


def hd_params(sites):
    return red_noise_params(sites) | {
        "gw_log10_A": sites["gw_log10_A"],
        "gw_gamma": sites["gw_gamma"],
    }


def curn_model():
    numpyro.factor("logL", curn_logl(curn_params(sample_sites())))


def hd_model():
    numpyro.factor("logL", hd_logl(hd_params(sample_sites())))


def load_pulsars(data_dir, num_pulsars):
    """The ``num_pulsars`` NANOGrav 15-yr pulsars with the fewest TOAs."""
    files = sorted(Path(data_dir).glob("v1p1_de440_pint_bipm2019-*.feather"))
    if not files:
        raise FileNotFoundError(
            f"No NANOGrav 15-yr feather files in {data_dir}; pass --data-dir with "
            "the data folder of a Discovery clone."
        )
    psrs = sorted((ds.Pulsar.read_feather(f) for f in files), key=lambda p: len(p.toas))
    return psrs[:num_pulsars]


def check_split(model, logl, to_params, rng_key, num_draws=8):
    """Only ``logL`` is likelihood, and it equals Discovery's logL at prior draws."""
    compiled = compile_model(model)
    assert compiled.likelihood_sites == ("logL",), compiled.likelihood_sites
    positions = compiled.sample_prior(rng_key, num_draws)
    draws = compiled.constrain(positions)
    ours = jax.vmap(compiled.loglikelihood_fn)(positions)
    theirs = jnp.stack(
        [
            logl(to_params(jax.tree.map(lambda x, i=i: x[i], draws)))
            for i in range(num_draws)
        ]
    )
    np.testing.assert_allclose(ours, theirs, rtol=1e-10)


p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
p.add_argument("--data-dir", default=os.environ.get("DISCOVERY_DATA"))
p.add_argument("--pulsars", type=int, default=5)
p.add_argument("--rn-components", type=int, default=10)
p.add_argument("--gw-components", type=int, default=5)
p.add_argument("--chains", type=int, default=16, help="TI chains, half per direction")
p.add_argument("--rungs", type=int, default=500)
p.add_argument("--smc-runs", type=int, default=4)
p.add_argument("--particles", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
# Discovery's CURN tutorial finds the data next to an editable install.
data_dir = args.data_dir or Path(ds.__path__[0]).parents[1] / "data"

psrs = load_pulsars(data_dir, args.pulsars)
curn_logl = makemodel_curn(psrs, args.rn_components, args.gw_components).logL
hd_logl = makemodel_hd(psrs, args.rn_components, args.gw_components).logL

key = jax.random.key(args.seed)
keys = jax.random.split(key, 5)
check_split(curn_model, curn_logl, curn_params, keys[0])
check_split(hd_model, hd_logl, hd_params, keys[1])
print(f"pulsars: {', '.join(p.name for p in psrs)}")
print(f"parameters: CURN {len(curn_logl.params)}, HD {len(hd_logl.params)}")
print("model split checked: only logL is tempered, and it equals Discovery's logL")

start = time.perf_counter()
ti = ThermodynamicIntegration(
    hd_model,
    reference=curn_model,
    num_chains=args.chains,
    ladder=args.rungs,
).run(keys[2])
ti_time = time.perf_counter() - start

start = time.perf_counter()
curn_posterior = TemperedSMC(curn_model, num_particles=args.particles).run(keys[3])
smc = TemperedSMC(
    hd_model,
    reference=curn_model,
    init=curn_posterior,
    num_particles=args.particles,
    num_independent_runs=args.smc_runs,
).run(keys[4])
smc_time = time.perf_counter() - start
smc_runs = np.asarray(smc.log_Z)
smc_mean, smc_err = smc_runs.mean(), smc_runs.std(ddof=1) / np.sqrt(smc_runs.size)


def show(label, value, error):
    print(f"  {label:34s} {float(value):8.3f} +- {float(error):.3f}")


print("log Bayes factor, HD against CURN:")
show("TI", ti.log_Z, ti.log_Z_err)
show("BAR", *ti.estimates["bar"])
show("AIS", *ti.estimates["ais"])
show(f"TemperedSMC, mean of {smc_runs.size} runs", smc_mean, smc_err)
show("TI gap (should be near 0)", *ti.gap)


def sigmas(a, ea, b, eb):
    return abs(float(a) - float(b)) / float(np.hypot(ea, eb))


print("checks (want under 3):")
print(
    f"  |TI - BAR| / error      {sigmas(ti.log_Z, ti.log_Z_err, *ti.estimates['bar']):.1f}"
)
print(f"  |gap| / error           {abs(float(ti.gap[0])) / float(ti.gap[1]):.1f}")
print(
    f"  |TI - SMC| / error      {sigmas(ti.log_Z, ti.log_Z_err, smc_mean, smc_err):.1f}"
)
print(f"took {ti_time:.0f} s for TI, {smc_time:.0f} s for TemperedSMC")
