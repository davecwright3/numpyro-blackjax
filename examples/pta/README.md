# Pulsar-timing example

`hd_bayes_factor.py` computes the log Bayes factor of Hellings-Downs (HD) correlations
against a common uncorrelated red noise (CURN) model on NANOGrav 15-year data. It uses
model-switch `ThermodynamicIntegration` and the likelihoods of
[Discovery](https://github.com/nanograv/discovery). The example is not part of the
package.

The `discovery` pixi environment installs upstream Discovery (`main` at 18ab4c0) from
git. Discovery's data files are not installed with it, so pass the `data` folder of a
Discovery clone:

```sh
pixi run -e discovery python examples/pta/hd_bayes_factor.py --data-dir ../discovery/data
```

With the defaults (the 5 pulsars with the fewest TOAs, 16 TI chains, and 500 rungs), it
took 17 min on a CPU. Five pulsars carry almost no evidence for or against HD
correlations, so the log Bayes factor is close to 0.

## Discovery's NumPyro wrappers and evidences

The evidence samplers (`ThermodynamicIntegration`, `TemperedSMC`, and `NestedSampling`)
temper the model's observed and `numpyro.factor` sites and treat its latent `sample`
sites as the prior. A prior term inside a factor is tempered with the likelihood, and
the evidence is wrong. `compile_model(model).likelihood_sites` lists the sites that
will be tempered.

| Wrapper in `discovery.samplers.numpyro` | Evidences and Bayes factors |
|---|---|
| `makemodel` | Correct: one `Uniform` site per parameter, the factor holds only `logL` |
| `makemodel_transformed` | Wrong: a `Normal(0, 10)` placeholder site, and the prior's Jacobian in the factor. Posterior sampling only |
| `makemodel_packed` (not in upstream `main`) | All parameters in one `theta` site, so two models with different parameters cannot share a path; `log_Z` is offset by $(n/2) \log 2\pi$ for `n = xi.size` |
