# Changelog

## Unreleased

First shareable version. Install from a clone. Blackjax is pinned to a commit on main
until a release contains the SMC fixes merged after 1.7.1.

- Ensemble MCMC: `ChEES` (recommended) and `AdjustedMCLMC`.
- Adaptive tempered SMC (`TemperedSMC`) with population-tuned HMC moves, a
  Gaussian-mixture global move, and reference paths for Bayes factors between two models.
- `IndependenceProposal`: your own proposal mixed into the global move.
- `NestedSampling`, a wrapper of Blackjax's nested slice sampler.
- Removed `LAPS`, `MEADS` and `PersistentSMC`, which did not beat `ChEES` or
  `TemperedSMC` on the benchmarks. The git tag `archive/laps-meads-persistent` has
  their code.
- Removed `prior_factor_sites` and the `infer={"smc_role": "prior"}` tag. Every
  observed and factor site is now likelihood. A prior written as `numpyro.factor`
  is treated as likelihood without a warning: write prior terms as `sample` sites.
- `to_arviz_adapter()` on every result, for `arviz.from_numpyro`, and
  `extra_fields=("lp",)` on `ChEES` and `AdjustedMCLMC` to record the log posterior
  density of each draw. `NestedSamplingResult.get_samples` takes `group_by_chain`.
- Apache-2.0 licence.
