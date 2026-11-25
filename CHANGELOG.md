# Changelog

## Unreleased

First shareable version. Install from git; Blackjax is pinned to a commit on main
until a release contains the SMC fixes merged after 1.7.1.

- Ensemble MCMC: `ChEES` (recommended), `AdjustedMCLMC`, `MEADS`, `LAPS` (experimental).
- Adaptive tempered SMC (`TemperedSMC`) and persistent sampling (`PersistentSMC`),
  with population-tuned HMC moves, a Gaussian-mixture global move, and reference
  paths for Bayes factors between two models.
- `IndependenceProposal`: a user-supplied proposal for the global move.
- `NestedSampling`, a wrapper of Blackjax's nested slice sampler.
- Apache-2.0 licence.
