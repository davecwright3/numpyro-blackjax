# Changelog

## Unreleased

First shareable version. Install from a clone. Blackjax is pinned to a commit on main
until a release contains the SMC fixes merged after 1.7.1.

- Ensemble MCMC: `ChEES` (recommended) and `AdjustedMCLMC`.
- Adaptive tempered SMC (`TemperedSMC`) with population-tuned HMC moves, a
  Gaussian-mixture global move, and reference paths for Bayes factors between two models.
- `IndependenceProposal`: your own proposal mixed into the global move.
- `NestedSampling`, a wrapper of Blackjax's nested slice sampler.
- `ThermodynamicIntegration`: log evidences and log Bayes factors from forward and
  backward HMC sweeps over a dense, fixed ladder (Malnati et al.), with TI, AIS, and BAR
  estimates from the same run, and `ladder_linear`, `ladder_power`, and `ladder_sigmoid`.
  The `ti` error comes from the spread over chains, or, with one chain per direction,
  from groups of consecutive rungs as in the paper (`result.ti_error_method`).
- `neyman_ladder` places rungs by the spread of the TI integrand (Malnati et al.
  Sec. 3.4), and `ThermodynamicIntegration.run_rounds` refines the ladder over rounds
  with one tuning.
- `ThermodynamicIntegration` with a number of rungs adapts its ladder by default: a
  linear round of `first_rungs` (250) rungs, then a Neyman round of the requested size
  (`result.first_round` keeps the first). `adapt=False` gives one linear sweep.
- `ThermodynamicIntegration.init_sweep`, `sweep_fn`, and `finish_sweep` run a TI sweep
  in chunks; the `SweepState` between chunks can be pickled to resume it.
- `ThermodynamicIntegration` warns when the mean HMC acceptance at any rung falls below
  0.1, with the $\beta$ range of those rungs.
- `ThermodynamicIntegration` interpolates the metric between pilots as a precision,
  linear in $\beta$. The log-linear interpolation it replaces gave too wide a metric
  where the posterior narrows fast in $\beta$, and chains stopped accepting there.
- `ThermodynamicIntegration` with a `reference` no longer needs `init`: the first
  pilot adapts at $\beta = 0$, the reference posterior, starting from the reference's
  prior.
- Removed `LAPS`, `MEADS`, and `PersistentSMC`, which did not beat `ChEES` or
  `TemperedSMC` on the benchmarks. The git tag `archive/laps-meads-persistent` has
  their code.
- Removed `prior_factor_sites` and the `infer={"smc_role": "prior"}` tag. Every
  observed and factor site is now likelihood. A prior written as `numpyro.factor`
  is treated as likelihood without a warning: write prior terms as `sample` sites.
- `to_arviz_adapter()` on every result, for `arviz.from_numpyro`, and
  `extra_fields=("lp",)` on `ChEES` and `AdjustedMCLMC` to record the log posterior
  density of each draw. `NestedSamplingResult.get_samples` takes `group_by_chain`.
- Apache-2.0 licence.
