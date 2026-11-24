# numpyro-blackjax-samplers

Blackjax samplers for any NumPyro model. Currently: adaptive tempered SMC and
persistent sampling, with population-tuned HMC moves, a global move for
multimodal posteriors, evidence estimates, and tempering between two models
for Bayes factors; and ensemble MCMC (ChEES, MEADS) running many chains in
lockstep; LAPS (ensemble MCLMC) is experimental.

## Install and test

```sh
pixi install
pixi run test
```

Blackjax is installed from GitHub main (fixes after 1.7.1 are needed); JAX is
CPU-only in the pixi environment. Enable float64 (``jax.config.update(
"jax_enable_x64", True)``); the low-rank metric needs it and evidence
estimates benefit.

## Quick start

```python
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro_blackjax_samplers import TemperedSMC

def model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    numpyro.sample("y", dist.Normal(mu, sigma), obs=y)

y = jnp.array([0.3, -1.2, 2.1, 0.8, 1.5])
result = TemperedSMC(model, num_particles=2048, num_independent_runs=4).run(
    jax.random.key(0), y
)
result.get_samples()          # constrained, equally weighted; works with Predictive
result.log_Z_mean, result.log_Z_std
```

The model's latent ``sample`` sites are the prior; observed sites and
``numpyro.factor`` sites are the likelihood that gets tempered. Put every
prior in a ``sample`` site: a prior hidden inside a factor would be tempered
too (see ``compile_model``).

## Samplers

- **``TemperedSMC``**: reweight -> resample -> tune -> move at the new
  temperature. Final particles are equally weighted and have been moved under
  the posterior.
- **``PersistentSMC``**: persistent sampling (Karamanis et al. 2025).
  Resamples from the particles of all previous temperatures, so it needs
  fewer temperature steps; the output is a weighted ensemble
  (``weighted_samples``, or ``get_samples`` to resample). Memory grows as
  ``max_steps x num_particles x dim``.

Both accept:

- ``metric``: ``"fisher_diag"`` (default), ``"score_diag"``,
  ``"variance_diag"``, ``"dense"``, ``geometry.fisher_low_rank(rank)``,
  ``geometry.block(sites)`` (dense on the named sites), or a callable
  ``(positions, grads) -> inverse_mass_matrix``.
- ``global_move``: an independence Metropolis-Hastings move with a Gaussian
  mixture proposal fitted to the particles. It is the only move that can
  carry particles between separated modes, and on the Phase 4 benchmarks it
  brings mode-weight errors down to the i.i.d. level. ``"auto"`` (default)
  uses it over all sites up to 32 dimensions; above that pass
  ``gmm_move(sites=[...])`` with the few multimodal sites.
- ``mutation=hmc_mutation(...)`` for full control of the move.

## Ensemble MCMC

```python
from numpyro_blackjax_samplers import ChEES

result = ChEES(model, num_chains=4096, num_warmup=500, num_samples=100).run(key, y)
result.print_summary()        # r_hat, n_eff, divergences
result.get_samples()          # constrained; works with Predictive
```

- **``ChEES``** (recommended): HMC whose step size and jittered trajectory
  length are tuned across all chains. Every chain does the same work per
  transition, so many chains vectorise well (NUTS does not). Warmup runs in
  two phases. In the first, every chain tunes its own step size and diagonal
  metric (Stan-style windows, vectorised HMC), and the phase extends itself
  while any chain is still far out or needs a much smaller step than the
  others. The second tunes the shared step size, trajectory length and
  metric from chains already in the posterior; the metric is each chain's
  variance averaged over chains, so spread *between* chains does not widen
  it (see the class docstring). Per gradient it needs 1.4–5x fewer
  evaluations per effective sample than NumPyro NUTS; its real advantage is
  that thousands of chains run as one batched computation.
- **Choosing hardware and sizes** (``benchmarks/results/``, molab RTX PRO
  6000 vs 20 CPU cores, float64, effective samples per second against NUTS
  with 20 parallel chains on the CPU):
  - GPU, 4096 chains, 100 draws per chain: 6–32x parallel NUTS; 1000 draws:
    27–215x. Warmup dominates the run time, so draws are nearly free: use
    100–1000 per chain. 10 draws per chain is only about as good as NUTS,
    but returns a converged answer in seconds.
  - CPU: ChEES with 4096 chains wins for cheap gradients (eight schools:
    6.8x), modestly for moderate ones (25-D logistic, 2000 rows: 1.6x), and
    loses for heavy ones (204-D hierarchical, 4000 rows: 0.3x). There, run
    NUTS with parallel chains.
  - Sequential NUTS on a GPU was 6–24x slower than on the CPU on these
    models: one small chain cannot fill a GPU. Expect that to reverse for
    likelihoods heavy enough that one gradient fills the device, where
    ChEES's batching also gains less.
  - Warmup: 200 steps sufficed on the small models; the 204-D model needed
    500 (with 200 it tuned a tiny step size and long trajectories: correct
    but about 9x more expensive). Check ``result.parameters``.
- Heavy likelihoods: the batched gradient of a 67-pulsar PTA noise model
  (4298 dimensions) saturates the GPU at ~64 chains, only ~10x one chain's
  throughput (``benchmarks/results/cw_stage1_molab.txt``). Measure
  gradients/s against the number of chains and stop where it levels off;
  thousands of chains is right only for cheap models. On that model ChEES
  (64 chains, cold start, 600 warmup steps) converges (nested R-hat
  <= 1.008) at 1-3x the ESS/s of one NUTS chain; the warmup is most of the
  cost. Started from draws already in the posterior it reached ~30x;
  ``init="advi"`` (a mean-field Gaussian fitted by ADVI, seconds) gets
  most of that: 1.45 ESS/s with 200 warmup steps, ~13x one NUTS chain.
- Compile time on heavy models: on that model's GPU runs most idle time was
  compilation, mostly of the eager operations that build the likelihood
  (each new matrix shape is autotuned for 2-3 s). Set
  ``JAX_COMPILATION_CACHE_DIR`` (with
  ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5``) so repeat runs skip it
  (617 s -> 191 s for a tiny run), and consider
  ``XLA_FLAGS=--xla_gpu_autotune_level=0`` (325 s, sampler no slower here).
- Why the warmup is built this way. Blackjax's ChEES warmup shares one step
  size across chains from the start and pools all chains into the metric.
  From a dispersed start this failed on hierarchical and pulsar-timing
  models: chains still in stiff regions (e.g. a decentered red-noise
  amplitude far from its posterior) set the step size for all, and the
  pooled metric, holding the spread between chains, came out 24x to 12,000x
  too wide. On a 458-D pulsar-timing model the step size fell to 2e-5–2e-3
  (NUTS: 0.23) and runs were 6–173 posterior sds off. With the per-chain
  first phase and the within-chain metric: step 0.29–0.31, nested R-hat
  1.003–1.008, means within 0.1 sd of NUTS (seeds 0–2, 300 and 600 warmup
  steps). On easy targets the per-chain phase costs up to ~1.7x more
  gradients per effective sample (more warmup). ``first_phase="ensemble"``
  and ``mass_matrix="diagonal"`` restore Blackjax's behaviour.
- Stuck chains: ChEES flags chains whose log density at the end of a warmup
  phase is far below the rest (default 20 robust sds) and warns. By default
  (``restart_outliers="frozen"``) flagged chains that also accepted almost
  no transition in the last quarter of the first phase are moved onto
  healthy ones: they never moved, so they are no evidence of a mode.
  ``restart_outliers=True`` moves every flagged chain, also slow ones,
  which would remove a genuine broad mode of much lower density (e.g. 3x
  wider in 200 dimensions); ``False`` moves none. Restarting happens before
  sampling, so it never biases the draws, and it is a bit-for-bit no-op when
  nothing is flagged.
- PersistentSMC vs ChEES (``benchmarks/smc_vs_chees.py``): ChEES is 1–20x
  more efficient per gradient and faster on both devices; use SMC for the
  evidence, Bayes factors, or posteriors where chains could get trapped.
- **``MEADS``**: generalized HMC with ensemble heuristics; usually worse than
  ChEES.
- **``LAPS``** (experimental): unadjusted then Metropolis-adjusted
  microcanonical Langevin over many chains; the draws are the chains' final
  states (``EnsembleResult``, one draw per chain, no r_hat). Not competitive
  on our benchmarks: 2200-3000 gradients per chain for one draw each, while
  ChEES chains of similar length give hundreds of effective samples each
  (``benchmarks/results/mcmc_vs_nuts_laps_cpu.txt``). Untested on GPU. Its
  burn-in is unpreconditioned:
  posteriors with very different scales need a larger ``num_burn_in``, and a
  warning is raised when the final acceptance shows it had not converged.
  Needs at least two dimensions.
- On GPUs in float32, set ``jax.config.update("jax_default_matmul_precision",
  "highest")``: TF32 matrix products biased every sampler on an
  ill-conditioned target.
- Chains start uniform in (-2, 2) in unconstrained space (NumPyro's default);
  ``init=`` also takes ``"prior"``, ``"advi"`` (draws from a mean-field
  Gaussian fitted by NumPyro's SVI: near the bulk, but less dispersed than
  the posterior, so r_hat is a weaker check), any NumPyro autoguide (for
  example ``init=AutoLowRankMultivariateNormal``), ``"pathfinder"`` (near the mode:
  bad for hierarchical models whose mode is far from the bulk), a previous
  result, or a dict.
- Many short chains: ordinary r_hat needs each chain to mix on its own, so
  with few draws per chain use nested R-hat (Margossian et al. 2024).
  ``superchains=K`` starts the chains in K groups that share a starting
  point, and ArviZ computes the statistic (at least 4 draws per chain):

  ```python
  import arviz as az
  result = ChEES(model, num_chains=4096, superchains=64, num_samples=10).run(key, y)
  az.rhat_nested(result.get_samples(group_by_chain=True),
                 superchain_ids=result.superchain_ids)
  ```
- An ``MCMCResult`` can seed a tempered path:
  ``TemperedSMC(model, reference=reference_model, init=mcmc_result_of_reference)``.

## Bayes factors by tempering between models

```python
stage1 = TemperedSMC(noise_model, ...).run(key1, data)
stage2 = TemperedSMC(signal_model, reference=noise_model, init=stage1, ...).run(key2, data)
stage2.log_Z   # log(Z_signal / Z_noise)
```

Both models must have the same latent sites and supports; a site only one
model uses can be added to the other with its prior and no likelihood. This
estimate is much less noisy than the difference of two separate evidences.

## Known limitations

- Tempering cannot keep a mode whose share of the tempered posterior becomes
  tiny at intermediate temperatures. Example: two equally weighted modes in 10
  dimensions whose widths differ by 3x; the narrow one holds about
  ``3**-10`` of the mass early on and every run loses it. Neither the global
  move nor persistent sampling can recover a mode with no particles.
- Agreement between independent runs cannot detect a mode that every run
  missed.

## Layout

| Path | Contents |
|---|---|
| ``src/numpyro_blackjax_samplers/model.py`` | prior/likelihood split, reference paths |
| ``.../geometry.py``, ``kernels.py``, ``gmm.py`` | metrics, HMC mutation, global move |
| ``.../smc/`` | tempered and persistent SMC steps and runners |
| ``.../mcmc/`` | ensemble MCMC: ChEES, MEADS, LAPS |
| ``benchmarks/`` | Phase 4 multimodal benchmarks; results in ``benchmarks/results/`` |
| ``examples/cw_discovery.py`` | CW search with Discovery, decentered coefficient likelihood by default (``pixi run -e examples``) |
| ``tempered_smc_numpyro_plan_v2.md`` | design decisions and status |
