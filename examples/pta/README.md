# Pulsar-timing examples

Continuous-wave (CW) searches on NANOGrav 15-year data with
[Discovery](https://github.com/nanograv/discovery). They drove much of the
package's development and stay here as examples. They are not part of the
package.

| File | What it is |
|---|---|
| `cw_discovery.py` | Two-stage CW search: noise posterior, then `TemperedSMC` from the noise model to the CW model, whose `log_Z` is the log Bayes factor |
| `cw_discovery_models.py` | NumPyro models around Discovery's decentered coefficient likelihood |
| `hd_bayes_factor.py` | Log Bayes factor of Hellings-Downs correlations against CURN from model-switch `ThermodynamicIntegration`, with upstream Discovery |
| `cw_fstat.py` | A fixed-noise F-statistic surrogate of the CW likelihood, and an `IndependenceProposal` built from it |
| `results/` | Benchmark results on the 67-pulsar array |
| `notebooks/` | The marimo notebook used for the GPU runs (paths are those of a molab sandbox) |

Discovery is imported from a checkout, not installed:

```sh
DISCOVERY_PATH=../discovery/src pixi run -e examples python examples/pta/cw_discovery.py --pulsars 3 --inject -13.5
```

The search is paused. Recovery of an injected signal is not yet demonstrated.

`hd_bayes_factor.py` uses upstream Discovery (`main` at 18ab4c0), which the
`discovery` pixi environment installs from git. Discovery's data files are not
installed with it, so pass the `data` folder of a Discovery clone:

```sh
pixi run -e discovery python examples/pta/hd_bayes_factor.py --data-dir ../discovery/data
```

With the defaults (the 5 pulsars with the fewest TOAs, 16 TI chains, 500 rungs) it took
17 min on a CPU. Five pulsars carry almost no evidence for or against HD correlations, so
the log Bayes factor is close to 0.

## Discovery's NumPyro wrappers and evidences

The evidence samplers (`ThermodynamicIntegration`, `TemperedSMC`, `NestedSampling`)
temper the model's observed and `numpyro.factor` sites and treat its latent `sample`
sites as the prior. A prior term inside a factor is tempered with the likelihood, and
the evidence is wrong. `compile_model(model).likelihood_sites` lists the sites that
will be tempered.

| Wrapper in `discovery.samplers.numpyro` | Evidences and Bayes factors |
|---|---|
| `makemodel` | Correct: one `Uniform` site per parameter, the factor holds only `logL` |
| `makemodel_transformed` | Wrong: a `Normal(0, 10)` placeholder site, and the prior's Jacobian in the factor. Posterior sampling only |
| `makemodel_packed` (not in upstream `main`) | All parameters in one `theta` site, so two models with different parameters cannot share a path; `log_Z` is offset by $(n/2) \log 2\pi$ for `n = xi.size` |
