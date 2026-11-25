# numpyro-blackjax-samplers

Blackjax samplers for any NumPyro model. The package has two families:

- Ensemble MCMC runs many chains in lockstep. ChEES is the recommended sampler. MEADS and LAPS (ensemble MCLMC) are also available, and LAPS is experimental.
- Adaptive tempered SMC and persistent sampling use population-tuned HMC moves and a global move for multimodal posteriors. They estimate the evidence and can temper between two models to compute Bayes factors.

**Contents**

- [Install](#install)
- [Quick start: ChEES](#quick-start-chees)
- [Quick start: tempered SMC](#quick-start-tempered-smc)
- [Choosing a sampler](#choosing-a-sampler)
- [ChEES](#chees)
  - [Starting points](#starting-points)
  - [Checking convergence with superchains](#checking-convergence-with-superchains)
  - [Stuck chains](#stuck-chains)
  - [How the warmup works](#how-the-warmup-works)
  - [Hardware and number of chains](#hardware-and-number-of-chains)
  - [Heavy likelihoods and compile time](#heavy-likelihoods-and-compile-time)
- [Adjusted MCLMC](#adjusted-mclmc)
- [MEADS and LAPS](#meads-and-laps)
- [Tempered SMC](#tempered-smc)
  - [Options](#options)
  - [Bayes factors by tempering between models](#bayes-factors-by-tempering-between-models)
  - [Known limitations](#known-limitations)
- [Nested sampling](#nested-sampling)
- [Repository layout](#repository-layout)

## Install

```sh
pixi install
pixi run test
```

The pixi environment installs Blackjax from GitHub main, because the package needs fixes made after Blackjax 1.7.1. JAX is CPU-only in the default environment. Enable float64 with `jax.config.update("jax_enable_x64", True)`. The low-rank metric needs it, and evidence estimates are more accurate with it.

On a GPU in float32, also set `jax.config.update("jax_default_matmul_precision", "highest")`. TF32 matrix products biased every sampler on an ill-conditioned target.

## Quick start: ChEES

```python
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro_blackjax_samplers import ChEES

jax.config.update("jax_enable_x64", True)

def model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    numpyro.sample("y", dist.Normal(mu, sigma), obs=y)

y = jnp.array([0.3, -1.2, 2.1, 0.8, 1.5])
result = ChEES(model, num_chains=1024, num_warmup=500, num_samples=100).run(
    jax.random.key(0), y
)
result.print_summary()   # r_hat, n_eff, divergences
result.get_samples()     # constrained draws; works with numpyro.infer.Predictive
result.parameters        # tuned step size, trajectory length, warmup diagnostics
```

`progress_bar=True` on `ChEES`, `TemperedSMC` and `PersistentSMC` shows tqdm bars while the compiled program runs. The loops report to the host through `jax.debug.callback`, as NumPyro's progress bar does. The draws are the same with and without the bars.

## Quick start: tempered SMC

```python
from numpyro_blackjax_samplers import TemperedSMC

result = TemperedSMC(model, num_particles=2048, num_independent_runs=4).run(
    jax.random.key(0), y
)
result.get_samples()                  # constrained, equally weighted
result.log_Z_mean, result.log_Z_std   # log evidence over the independent runs
```

The model's latent `sample` sites are the prior. Observed sites and `numpyro.factor` sites are the likelihood, and SMC tempers the likelihood. Put every prior in a `sample` site, because SMC would temper a prior written as a factor. See `compile_model` for declaring prior factors.

## Choosing a sampler

| Need | Sampler |
|---|---|
| Posterior draws, many chains on a GPU or cheap gradients on a CPU | `ChEES`, or `AdjustedMCLMC` when gradients dominate the cost |
| Evidence, Bayes factors, or posteriors where chains could get trapped between modes | `TemperedSMC` or `PersistentSMC` |
| A second evidence estimate by a different method | `NestedSampling` |
| Heavy likelihood on a CPU | NumPyro NUTS with parallel chains |

On the benchmarks in `benchmarks/smc_vs_chees.py`, ChEES needed 1 to 20 times fewer gradients than PersistentSMC for the same accuracy, and it ran faster on both CPU and GPU.

## ChEES

ChEES is HMC with a jittered trajectory length. The warmup tunes the step size and trajectory length across all chains. Every chain does the same number of leapfrog steps per transition, so thousands of chains run as one batched computation. NUTS chains cannot be batched this way. Per gradient, ChEES needed 1.4 to 5 times fewer evaluations per effective sample than NumPyro NUTS on the CPU benchmarks.

### Starting points

By default ChEES fits NumPyro's `AutoDiagonalNormal` guide by SVI and starts the chains from its draws (`init="advi"`). The ELBO keeps the guide near the bulk of the posterior, not at the mode. On a 4298-D pulsar-timing model this cut the warmup needed from 600 to 200 steps. The draws are less dispersed than the posterior, so `r_hat` is a weaker check than from a dispersed start.

<details>
<summary>Other choices for <code>init</code></summary>

```python
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal

ChEES(model, init=AutoLowRankMultivariateNormal)   # any autoguide class or instance
ChEES(model, init="uniform")      # uniform in (-2, 2) in unconstrained space, NumPyro's NUTS default
ChEES(model, init="prior")        # prior draws
ChEES(model, init="pathfinder")   # draws from Pathfinder runs
ChEES(model, init=previous_result)  # draws from an SMC or MCMC result
```

Pathfinder's Gaussian sits near the posterior mode. That is a good start when the mode is in the bulk, as in a 24-D hierarchical model where it fixed stuck chains. It is a bad start for hierarchical models whose mode is far from the bulk. On the 4298-D pulsar-timing model the mode is hundreds of posterior sds out in some red-noise parameters, and ChEES collapsed from it.

MEADS and LAPS accept the same `init` values. They default to `"uniform"`.
</details>

### Checking convergence with superchains

Ordinary `r_hat` needs each chain to mix on its own. With few draws per chain, use nested R-hat (Margossian et al. 2024). `superchains=K` starts the chains in K groups, and the chains in a group share a starting point. ArviZ computes the statistic and needs at least 4 draws per chain:

```python
import arviz as az

result = ChEES(model, num_chains=4096, superchains=64, num_samples=10).run(key, y)
az.rhat_nested(result.get_samples(group_by_chain=True),
               superchain_ids=result.superchain_ids)
```

### Stuck chains

ChEES flags a chain whose log density at the end of a warmup phase is more than 20 robust standard deviations below the median, and it warns if any chain is still flagged when sampling starts. `result.parameters` records the counts.

<details>
<summary>The <code>restart_outliers</code> options</summary>

- `"frozen"` (default) moves a flagged chain onto a healthy one only if it also accepted almost no transitions in the last quarter of the first phase. A chain that never moved is no evidence of a mode.
- `True` moves every flagged chain, including slow ones. That would remove a real broad mode of much lower density, such as one 3 times wider in 200 dimensions.
- `False` moves none.

Restarts happen before sampling, so they do not bias the draws. When no chain is flagged, the run is bit-for-bit the same as without restarts.
</details>

### How the warmup works

The warmup has two phases. In the first, each chain tunes its own step size and diagonal metric with Stan-style windows. The first phase extends itself while any chain is still far from the others in log density or needs a step size 10 times smaller than the median. The second phase tunes the shared step size, trajectory length and metric from chains already in the posterior. The metric is each chain's variance averaged over chains, so the spread between chains does not widen it.

<details>
<summary>Why not Blackjax's ChEES warmup</summary>

Blackjax's ChEES warmup shares one step size across chains from the start and pools all chains into the metric. From a dispersed start this failed on hierarchical and pulsar-timing models. Chains still in stiff regions, such as a decentered red-noise amplitude far from its posterior, set the step size for all chains. The pooled metric included the spread between chains and came out 24 to 12,000 times too wide. On a 458-D pulsar-timing model the step size fell to between 2e-5 and 2e-3, against 0.23 for NUTS, and the posterior means were 6 to 173 posterior sds off.

With the per-chain first phase and the within-chain metric, the same model ran with step sizes of 0.29 to 0.31 and nested R-hat of 1.003 to 1.008, and the means were within 0.1 sd of NUTS (seeds 0 to 2, 300 and 600 warmup steps). On easy targets the per-chain phase cost up to 1.7 times more gradients per effective sample, because the warmup is longer.

`first_phase="ensemble"` and `mass_matrix="diagonal"` restore Blackjax's behaviour.
</details>

### Hardware and number of chains

<details>
<summary>GPU and CPU benchmarks</summary>

These numbers compare effective samples per second against NumPyro NUTS with 20 parallel chains on the CPU. The GPU was a molab RTX PRO 6000, the CPU had 20 cores, and all runs used float64. The results are in `benchmarks/results/`.

- GPU, 4096 chains: with 100 draws per chain ChEES was 6 to 32 times faster than parallel NUTS, and with 1000 draws 27 to 215 times. Warmup is most of the run time, so 100 to 1000 draws per chain cost little extra. With 10 draws per chain ChEES was about as fast as NUTS, but it returned a converged answer in seconds.
- CPU, 4096 chains: ChEES was 6.8 times faster for cheap gradients (eight schools) and 1.6 times faster for moderate ones (25-D logistic regression, 2000 rows). It was 0.3 times as fast for heavy ones (204-D hierarchical model, 4000 rows). For heavy models on a CPU, use NUTS with parallel chains.
- One NUTS chain on a GPU was 6 to 24 times slower than on the CPU on these models, because one small chain cannot fill a GPU. This may reverse for likelihoods heavy enough that one gradient fills the device, where ChEES also gains less from batching.
- Warmup: 200 steps were enough on the small models. The 204-D model needed 500. With 200 it tuned a tiny step size and long trajectories, which gave correct draws at about 9 times the cost. Check `result.parameters`.
</details>

### Heavy likelihoods and compile time

For a heavy likelihood the GPU saturates at a few chains. The batched gradient of a 67-pulsar PTA noise model (4298 dimensions) saturated the GPU at about 64 chains, at about 10 times the throughput of one chain (`benchmarks/results/cw_stage1_molab.txt`). Measure gradients per second against the number of chains and stop where it levels off. Thousands of chains suit only cheap models.

<details>
<summary>Results on the 67-pulsar model</summary>

- From a uniform start with 600 warmup steps, ChEES with 64 chains converged (nested R-hat at most 1.008) at 1 to 3 times the ESS per second of one NUTS chain. The warmup was most of the cost.
- Started from draws already in the posterior, ChEES reached about 30 times the ESS per second of one NUTS chain.
- With `init="advi"` and 200 warmup steps it reached 1.45 ESS per second, about 13 times one NUTS chain.
</details>

<details>
<summary>Cutting compile time</summary>

On the 67-pulsar GPU runs most of the idle time was compilation. Most of it went to the eager operations that build the likelihood, because XLA autotunes each new matrix shape for 2 to 3 s. A persistent compilation cache lets repeat runs skip it:

```sh
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5
```

This cut a tiny run from 617 s to 191 s. Turning off GEMM autotuning with `XLA_FLAGS=--xla_gpu_autotune_level=0` brought the same run to 325 s, and the sampler ran no slower on this model. Run with `JAX_LOG_COMPILES=1` to see what compiles.
</details>

## Adjusted MCLMC

`AdjustedMCLMC` runs Metropolis-adjusted microcanonical HMC (Robnik et al. 2025) on many chains, with Blackjax's `adjusted_mclmc_dynamic` kernel. The warmup tunes the ensemble together, as ChEES does:

- all chains share one step size and one diagonal metric;
- dual averaging targets the acceptance rate averaged over chains;
- Stan-style windows re-estimate the metric from the draws of every chain;
- a pilot run sets the trajectory length from the autocorrelation over all chains, by Blackjax's rule, and the step size is adapted again.

It returns an `MCMCResult`, like ChEES. It needs at least two latent dimensions.

<details>
<summary>Results against ChEES</summary>

Gradients per effective sample in the sampling phase, 64 chains, 1000 warmup and 1000 sampling steps, one seed, laptop GPU (`benchmarks/results/adjusted_mclmc_gpu.txt`):

| Target | AdjustedMCLMC | ChEES |
|---|---|---|
| 5-d correlated Gaussian | 5.5 | 8.1 |
| eight schools, non-centred | 4.5 | 8.2 |
| logistic regression, 25-d | 5.3 | 7.6 |
| hierarchical regression, 204-d | 25.5 | 47 |

Per second, AdjustedMCLMC was 7 times slower than ChEES on the 5-d Gaussian, 3 times slower on eight schools, and as fast or faster on the other two. Each chain draws its own number of integration steps, and vectorised chains wait for the longest one.

Without the trajectory-length pilot (`tune_trajectory=False`, 2 integration steps on average) the hierarchical model needed 72 gradients per effective sample. The Fisher metric (`metric="fisher_diag"`) halved that, but was no better than the variance metric once the pilot set the trajectory length.
</details>

## MEADS and LAPS

`MEADS` is generalized HMC with ensemble heuristics for the step size, damping and metric. It did worse than ChEES on the benchmarks.

`LAPS` (experimental) runs unadjusted, then Metropolis-adjusted, microcanonical Langevin dynamics over many chains. The draws are the chains' final states, one per chain, returned as an `EnsembleResult` with no `r_hat`.

<details>
<summary>LAPS results and limits</summary>

- LAPS spent 2200 to 3000 gradients per chain for one draw each, while ChEES chains of similar length gave hundreds of effective samples each (`benchmarks/results/mcmc_vs_nuts_laps_cpu.txt`). It has not been tested on a GPU.
- The burn-in has no preconditioning, so posteriors with very different scales need a larger `num_burn_in`. LAPS warns when the final acceptance rate shows the burn-in had not converged.
- LAPS needs at least two dimensions.
</details>

## Tempered SMC

`TemperedSMC` reweights, resamples, tunes and moves the particles at each new temperature. The final particles are equally weighted and have been moved under the posterior.

`PersistentSMC` implements persistent sampling (Karamanis et al. 2025). It resamples from the particles of all previous temperatures, so it needs fewer temperature steps. The output is a weighted ensemble: use `weighted_samples`, or `get_samples` to resample. Memory grows as `max_steps * num_particles * dim`.

An `MCMCResult` can seed a tempered path: `TemperedSMC(model, reference=reference_model, init=mcmc_result_of_reference)`.

### Options

<details>
<summary><code>metric</code>, <code>global_move</code> and <code>mutation</code></summary>

- `metric` sets the HMC metric. The choices are `"fisher_diag"` (default), `"score_diag"`, `"variance_diag"`, `"dense"`, `geometry.fisher_low_rank(rank)`, `geometry.block(sites)` (dense on the listed sites), or a function `(positions, grads) -> inverse_mass_matrix`.
- `global_move` adds an independence Metropolis-Hastings move with a Gaussian mixture proposal fitted to the particles. It is the only move that carries particles between separated modes. On the multimodal benchmarks in `benchmarks/` it brought mode-weight errors down to the level of i.i.d. sampling. `"auto"` (default) uses it over all sites up to 32 dimensions. Above that, pass `gmm_move(sites=[...])` with the few multimodal sites.
- `mutation=hmc_mutation(...)` gives full control of the HMC move.
</details>

### Bayes factors by tempering between models

```python
stage1 = TemperedSMC(noise_model, ...).run(key1, data)
stage2 = TemperedSMC(signal_model, reference=noise_model, init=stage1, ...).run(key2, data)
stage2.log_Z   # log(Z_signal / Z_noise)
```

Both models must have the same latent sites and supports. To use a site in only one model, add it to the other with its prior and no likelihood. This estimate is much less noisy than the difference of two separate evidences.

### Known limitations

- Tempering cannot keep a mode whose share of the tempered posterior becomes tiny at intermediate temperatures. For example, take two equally weighted modes in 10 dimensions, one 3 times wider than the other. Early in the path the narrow mode holds about $3^{-10}$ of the mass, and every run loses it. Neither the global move nor persistent sampling can recover a mode with no particles.
- Agreement between independent runs cannot detect a mode that every run missed.

## Nested sampling

`NestedSampling` wraps Blackjax's nested slice sampler. It splits the prior and the likelihood as `TemperedSMC` does, and every prior must be proper.

```python
from numpyro_blackjax_samplers import NestedSampling

result = NestedSampling(model, num_live=1000).run(jax.random.key(0), data)
result.print_summary()
result.log_Z, result.log_Z_err
samples = result.get_samples(jax.random.key(1), 4000)     # resampled, constrained
samples, log_w = result.get_weighted_samples()            # every point and its weight
```

A `NestedSamplingResult` can be the `init` of `ChEES`, `TemperedSMC` or `PersistentSMC`.

<details>
<summary>Accuracy against tempered SMC</summary>

On the two-mode targets in `benchmarks/`, 8 runs each with 1000 live points and the default settings:

| Target | log Z scatter between runs | reported `log_Z_err` | mode-weight rms error |
|---|---|---|---|
| 2d, equal modes | 0.05 | 0.07 | 0.03 |
| 10d, equal modes | 0.16 | 0.16 | 0.07 |
| 10d, 80/20 modes | 0.20 | 0.16 | 0.03 |
| 10d, widths 0.2 and 0.3 | 0.40 | 0.16 | 0.21 |

`TemperedSMC` with the global move has a log Z scatter of 0.03 to 0.05 on the same targets. Use nested sampling as a second, independent evidence estimate. Full results are in `benchmarks/results/nested_sampling.txt`.
</details>

## Repository layout

| Path | Contents |
|---|---|
| `src/numpyro_blackjax_samplers/model.py` | prior and likelihood split, reference paths |
| `src/numpyro_blackjax_samplers/geometry.py`, `kernels.py`, `gmm.py` | metrics, HMC mutation, global move |
| `src/numpyro_blackjax_samplers/smc/` | tempered and persistent SMC |
| `src/numpyro_blackjax_samplers/mcmc/` | ChEES, AdjustedMCLMC, MEADS, LAPS |
| `src/numpyro_blackjax_samplers/nested.py` | nested sampling |
| `benchmarks/` | benchmark scripts; results in `benchmarks/results/` |
| `examples/cw_discovery.py` | continuous-wave search on a pulsar timing array with Discovery (`pixi run -e examples`) |
| `tempered_smc_numpyro_plan_v2.md` | design decisions and status |
