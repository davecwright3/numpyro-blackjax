# numpyro-blackjax

Blackjax samplers for any NumPyro model. Write the model in NumPyro, then sample it with:

- `ChEES`, HMC with a jittered trajectory length, run on many chains in lockstep;
- `AdjustedMCLMC`, Metropolis-adjusted microcanonical HMC on many chains;
- `TemperedSMC`, adaptive tempered SMC, which also estimates the evidence and can temper
  from one model to another to compute a Bayes factor;
- `NestedSampling`, a wrapper of Blackjax's nested slice sampler, for a second evidence
  estimate.

The results work with NumPyro's tools: `get_samples()` returns constrained draws that
`numpyro.infer.Predictive` accepts, and `print_summary()` reports `r_hat` and `n_eff`.

The package is alpha. The API may change.

## Install

The package needs SMC fixes that Blackjax merged after its 1.7.1 release, so it pins
Blackjax to a commit on main and is not on PyPI. Install it from a clone:

```sh
pip install .            # or: pixi install && pixi run test
```

It needs Python 3.13 or later, because Blackjax main does. JAX installs CPU-only. For a
GPU, install the CUDA build of JAX (`pixi install -e gpu` does this).

Enable float64 with `jax.config.update("jax_enable_x64", True)`. Evidence estimates are
more accurate with it, and the low-rank metric needs it. On a GPU in float32, also set
`jax.config.update("jax_default_matmul_precision", "highest")`, because TF32 matrix
products biased every sampler on an ill-conditioned target.

## Quick start

```python
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro_blackjax import ChEES, TemperedSMC

jax.config.update("jax_enable_x64", True)


def model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    numpyro.sample("y", dist.Normal(mu, sigma), obs=y)


y = jnp.array([0.3, -1.2, 2.1, 0.8, 1.5])

result = ChEES(model, num_chains=1024, num_warmup=500, num_samples=100).run(
    jax.random.key(0), y
)
result.print_summary()
result.parameters  # tuned step size, trajectory length, warmup diagnostics

smc = TemperedSMC(model, num_particles=2048, num_independent_runs=4).run(
    jax.random.key(1), y
)
smc.get_samples()  # equally weighted draws
smc.log_Z_mean, smc.log_Z_std  # log evidence over the independent runs
```

SMC tempers the likelihood. The model's latent `sample` sites are the prior, and observed
sites and `numpyro.factor` sites are the likelihood. Put every prior in a `sample` site.

`progress_bar=True` shows tqdm bars on `ChEES` and `TemperedSMC` without changing the
draws.

## Choosing a sampler

| Need | Sampler |
|---|---|
| Posterior draws from many chains on a GPU, or cheap gradients on a CPU | `ChEES` |
| The same, when gradients dominate the cost | `AdjustedMCLMC` |
| The evidence, a Bayes factor, or a posterior with several modes | `TemperedSMC` |
| A second evidence estimate by a different method | `NestedSampling` |
| An evidence or Bayes factor from a dense ladder, with forward and backward sweeps | `ThermodynamicIntegration` |
| A heavy likelihood on a CPU | NumPyro NUTS with parallel chains |

## ChEES

All chains run the same number of leapfrog steps per transition, so thousands of chains
run as one batched computation. On four CPU benchmark targets (5 to 204 dimensions, 64
chains, 3 seeds), ChEES needed 1.4 to 5 times fewer sampling gradients per effective
sample than NumPyro NUTS with either warmup, and returned 2 to 40 times more effective
samples per second (`benchmarks/results/2026-11-26_chees-warmups-cpu`).

The warmup has two phases. In the first, each chain tunes its own step size and diagonal
metric. This phase extends itself while any chain is far behind the others in log density
or needs a much smaller step size. In the second phase the chains share one step size,
trajectory length and metric. The metric is the within-chain variance averaged over
chains, so the spread between unconverged chains does not widen it. Blackjax's own ChEES
warmup shares the step size and pools the metric from the start. From a dispersed start on
hierarchical models that gave step sizes 100 to 10,000 times too small.
`warmup="blackjax"` runs Blackjax's own warmup instead. On the four CPU targets, which
start well and converge easily, the default warmup cost 1.5 to 3.2 times more gradients
per effective sample than `warmup="blackjax"` once warmup is counted, and up to 4 times
the wall time. Its advantage is on hard targets: it is the warmup that converged on the
458- and 4298-dimensional pulsar-timing models in `examples/pta`.

Options worth knowing:

- `init="advi"` (default) starts the chains from draws of an `AutoDiagonalNormal` guide
  fitted by SVI. Other choices are `"uniform"`, `"prior"`, `"pathfinder"`, any NumPyro
  autoguide, or a previous result.
- `superchains=K` starts the chains in K groups that share a starting point, for nested
  R-hat (Margossian et al. 2024) when each chain has few draws:
  `arviz.rhat_nested(result.get_samples(group_by_chain=True),
  superchain_ids=result.superchain_ids)`.
- ChEES flags a chain whose log density ends a warmup phase more than 20 robust standard
  deviations below the median. With `restart_outliers="frozen"` (default) it moves a
  flagged chain onto a healthy one if the chain also stopped accepting moves.
  `restart_outliers=True` moves every flagged chain, and `False` moves none.

Size the number of chains to the hardware. A cheap model fills a GPU at about 1024 to 4096
chains. A heavy likelihood may fill it at 64. Measure gradients per second against the
number of chains and stop where it levels off. With 4096 chains on a GPU and 100 draws per
chain, ChEES with Blackjax's warmup returned 6 to 32 times more effective samples per
second than NUTS with 20 parallel CPU chains. This was measured before the per-chain
warmup became the default and has not been rerun. For a heavy model on a CPU, NUTS was faster.

If compilation dominates the run time, a persistent compilation cache lets repeat runs
skip it:

```sh
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5
```

On a GPU, `XLA_FLAGS=--xla_gpu_autotune_level=0` also skips 2 to 3 s of autotuning for
each new matrix shape.

## AdjustedMCLMC

`AdjustedMCLMC` runs Blackjax's `adjusted_mclmc_dynamic` kernel on many chains. The
chains share one step size and diagonal metric, and a pilot run sets the trajectory length.
It returns an `MCMCResult`, like ChEES, and needs at least two latent dimensions. On the
benchmarks it needed 1.4 to 1.8 times fewer gradients per effective sample than ChEES, but
each chain draws its own number of steps, and vectorised chains wait for the longest. It
was up to 7 times slower than ChEES per second on small models.

## TemperedSMC

At each temperature `TemperedSMC` reweights, resamples, tunes an HMC move on the particles
and moves them. The final particles are equally weighted.

The move is set by `mutation=hmc_mutation(...)`; the default is `hmc_mutation()`.

- Its first argument sets the HMC metric: `"fisher_diag"` (default), `"score_diag"`,
  `"variance_diag"`, `"dense"`, `geometry.fisher_low_rank(rank)`,
  `geometry.block(sites)`, or a function `(positions, grads) -> inverse_mass_matrix`.
- `num_mcmc_steps` sets the HMC sweeps per temperature (default 5).
- `global_move` adds an independence Metropolis-Hastings move with a Gaussian mixture
  fitted to the particles. It moves particles between separated modes. On the mixture
  benchmarks it brought mode-weight errors down to those of i.i.d. sampling. `"auto"`
  (default) uses it over all sites up to 32 dimensions. Above that, pass
  `gmm_move(sites=[...])` with the multimodal sites.
- `gmm_move(proposal=IndependenceProposal(sample, log_prob))` mixes your own proposal
  into the global move, for example one built from a cheap approximation of the
  likelihood.
- A `kernels.Mutation(init, apply)` of your own replaces HMC altogether.

To compute a Bayes factor, temper from one model to the other:

```python
first = TemperedSMC(model_a, num_particles=2048).run(key1, data)
path = TemperedSMC(model_b, reference=model_a, init=first, num_particles=2048).run(
    key2, data
)
path.log_Z  # log(Z_b / Z_a)
```

A latent site in both models must have the same shape and support in each. The models may
differ in their other sites: the path then runs over the union of the sites, and each
model's density gains the prior of the sites only the other model has. Starting points
from the reference lack the sites only the model has; those are drawn from the model's
prior given the other sites. A prior written as `numpyro.factor` counts as likelihood and
is not carried over, so write such priors as `sample` sites.

On the nested Gaussian models in `tests/test_paths.py`, the direct path's scatter between
runs was under half that of the difference of two separate evidences. `init` also accepts
an `MCMCResult` or a `NestedSamplingResult` of the reference model.

Tempering cannot keep a mode whose share of the tempered posterior becomes tiny at
intermediate temperatures. With two equally weighted modes in 10 dimensions, one 3 times
wider than the other, the narrow mode holds about $3^{-10}$ of the mass early in the path,
and every run loses it. Agreement between independent runs cannot detect a mode that
every run missed.

## NestedSampling

```python
from numpyro_blackjax import NestedSampling

result = NestedSampling(model, num_live=1000).run(jax.random.key(0), y)
result.log_Z, result.log_Z_err
samples = result.get_samples(jax.random.key(1), 4000)  # resampled, constrained
```

Every prior must be proper. On the two-mode benchmarks the log Z scatter between runs was
0.05 to 0.40, against 0.03 to 0.05 for `TemperedSMC` with the global move
(`benchmarks/results/nested_sampling.txt`). Use it as an independent check.

## ThermodynamicIntegration

```python
from numpyro_blackjax import ThermodynamicIntegration, ladder_power

ti = ThermodynamicIntegration(model, num_chains=64, ladder=2000)
result = ti.run(jax.random.key(0), y)
result.log_Z, result.log_Z_err  # the TI estimate
result.estimates["bar"]  # (value, error, method): Bennett's acceptance ratio
result.estimates  # {"ti", "ais", "bar"}
result.gap  # downward minus upward TI; many errors wide means too few rungs
```

The method follows Malnati, Kralj & Olum (arXiv 2610.24354). `ladder` is a number of
rungs or an array from `ladder_linear`, `ladder_power` or `ladder_sigmoid`. A number of
rungs is adaptive by default: `run` sweeps a linear ladder of `first_rungs` rungs (250,
clipped to `ladder`), places `ladder` rungs with `neyman_ladder`, sweeps those with the
same tuning, and returns the second round, with the first in `result.first_round`. An
array ladder is used as given, and `adapt=False` gives one sweep on the linear ladder.
Pilot ChEES warmups at a few fixed $\beta$ (`tune`) set the HMC step size, diagonal
metric and trajectory length, and the settings are interpolated between pilots. Half the
chains then go up the ladder and half come down, with one HMC transition per rung. The
result reports thermodynamic integration (`ti`), annealed importance sampling (`ais`) and
Bennett's acceptance ratio (`bar`) from the same sweep. The `ti` error comes from the
spread of the per-chain integrals. It is NaN with one chain per direction
(`num_chains=2`), and with few chains it rests on few degrees of freedom, so use at least
16 chains (8 per direction) for an error bar. It does not include lag bias: check `gap`,
and use more rungs if it is many errors wide. The paper ran one chain per direction and
estimated the error from groups of rungs along the ladder. On the 20-D Gaussian and the
paper's toy model, that error ranged from 4x too large to 3.5x too small, so this
package does not offer it.

Compare `bar` with `log_Z`. On the 20-D Gaussian of `tests/test_ti.py`, with 64 chains
and 16 seeds per setting (`benchmarks/results/2026-11-27_ti-lag`), BAR's bias was
consistent with zero from 1000 linear rungs on, while TI was still up to 0.9 below the
truth there. On 250 linear rungs both were biased: BAR by 2 to 3 and TI by 6 to 7.
On the same Gaussian, a 250-rung linear round followed by 1000 Neyman rungs gave TI bias
-0.05 ± 0.06 and a gap of 8.0, against -0.34 ± 0.14 and 28.7 for 1000 linear rungs
(`benchmarks/results/2026-11-27_ti-neyman`, 16 seeds); that is why the default adapts.

`run(key, ..., tuning=ti.tune(key0, ...))` reuses a tuning, which is a NamedTuple of
arrays that can be pickled. For a Bayes factor, pass `reference=` and `init=` draws from
the reference posterior, as for `TemperedSMC`. `run` raises `ValueError` if the
integrand is not finite at a rung.

To place rungs where they help, refine the ladder over rounds (Malnati et al. Sec. 3.4):

```python
from numpyro_blackjax import neyman_ladder, run_rounds

results = run_rounds(ti, jax.random.key(0), y, rounds=(10000, 100000))
results[-1].log_Z  # the last round is the answer
ladder = neyman_ladder(results[0], 10000)  # the same step, for your own loop
```

`neyman_ladder` makes the rung density proportional to the standard deviation of the
integrand, estimated in 10 groups of rungs as in the paper (`method="groups"`). A floor
keeps every region at least 0.1 of the mean density. `method="smoothed"` estimates the
spread at each rung across chains instead; it is experimental and needs 4 chains or more.
Round 1 runs on the sampler's own ladder (linear for a number of rungs, without the
adaptive default), and `rounds` gives the sizes of the later rounds. Rounds share one tuning and are not combined.

A long sweep can run in chunks and resume after an interruption:

```python
from numpyro_blackjax import finish_sweep, init_sweep

step = ti.sweep_fn(y)  # compiles once; holds the model arguments
state = init_sweep(ti, key, y, tuning=tuning)
while int(state.step) < len(ti.betas):
    state = step(state, 10_000)  # pickle `state` between chunks
result = finish_sweep(ti, state, y)  # ti.run(key, y, tuning=tuning) with adapt=False
```

The chunk API sweeps `ti.betas` as given, with no adaptive first round. The state holds
arrays only, including the ladder and the tuning. After a resume in a
new process, make a new `step` with the same model arguments.

## ArviZ

Every result except `TIResult`, which holds no posterior draws, converts to an ArviZ
`DataTree` through `arviz.from_numpyro`, with every keyword it takes:

```python
import arviz as az

result = ChEES(model, num_chains=64, extra_fields=("lp",)).run(jax.random.key(0), y)
tree = az.from_numpyro(result.to_arviz_adapter(), log_likelihood=True)
```

The `sample_stats` group holds `acceptance_rate`, `diverging` and `n_steps`. As in
NumPyro, other per-draw stats are recorded only on request. `extra_fields=("lp",)` adds
`lp`, the log posterior density up to a constant in unconstrained space, including the
log-Jacobian of the constraining transforms.

`TemperedSMCResult.to_arviz_adapter(run=None)` gives the pooled particles, or one run's,
on a single `sample` dim. It raises `ValueError` if a selected run stopped at
`max_steps`. `NestedSamplingResult.to_arviz_adapter(rng_key, num_samples)` resamples the
points by weight once and gives them as one chain, as NumPyro's jaxns sampler does with
`get_samples(..., group_by_chain=True)`. Repeated points are exact copies, so ArviZ's
effective sample size overstates the information in them.

## Examples and benchmarks

- `examples/` has short scripts: ChEES on eight schools, TemperedSMC on a mixture, a
  Bayes factor by tempering between two models, and nested sampling against SMC. Run them
  with `pixi run python examples/<name>.py`.
- `examples/pta/` has continuous-wave searches in pulsar-timing data with Discovery,
  which drove much of the development.
- `benchmarks/` has the benchmark scripts, and `benchmarks/results/` their output.

## License

Apache-2.0.
