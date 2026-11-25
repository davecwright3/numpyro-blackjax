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
- Apache-2.0 licence.
