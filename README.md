# numpyro-blackjax

Blackjax samplers for any NumPyro model. Write the model in NumPyro, then sample it with
one of these:

- `ThermodynamicIntegration` estimates the evidence or a Bayes factor from forward and
  backward HMC sweeps over a dense ladder of temperatures.
- `ChEES` runs HMC with a jittered trajectory length on many chains in lockstep.
- `AdjustedMCLMC` runs Metropolis-adjusted microcanonical HMC on many chains.
- `TemperedSMC` runs adaptive tempered SMC. It also estimates the evidence, and it can
  temper from one model to another to compute a Bayes factor.
- `NestedSampling` wraps Blackjax's nested slice sampler, for a second evidence
  estimate.

The results work with NumPyro's tools:

- `get_samples()` returns constrained draws that `numpyro.infer.Predictive` accepts.
- `print_summary()` reports `r_hat` and `n_eff`.

The package is alpha. The API may change.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Choosing a sampler](#choosing-a-sampler)
- [ThermodynamicIntegration](#thermodynamicintegration)
- [ChEES](#chees)
- [AdjustedMCLMC](#adjustedmclmc)
- [TemperedSMC](#temperedsmc)
- [NestedSampling](#nestedsampling)
- [ArviZ](#arviz)
- [Examples and benchmarks](#examples-and-benchmarks)
- [License](#license)

## Install

The package needs SMC fixes that Blackjax merged after its 1.7.1 release. It pins
Blackjax to a commit on main, so it is not on PyPI. Install it from a clone with pip, uv,
or pixi:

```sh
pip install .

# or uv
uv sync --extra test
uv run pytest

# or pixi
pixi install
pixi run test
```

It needs Python 3.13 or later, because Blackjax main does. pixi pins Python 3.13. uv
picks the newest Python it finds; the fast test tier passes on 3.14.

`pytest` runs the fast and correctness tiers; `pytest -m "not slow"` runs only the fast
tier, and `pytest -m benchmark` the benchmark tests. The tests keep JAX's compiled
functions in `.cache/jax` (set `JAX_COMPILATION_CACHE_DIR` to move it); with that cache
warm, the fast tier takes about 3 minutes on 4 CPU cores, against 8 minutes cold.
`pixi run cov` runs the fast and correctness tiers with line and branch coverage
(`pytest --cov`; extra pytest arguments go after it).

JAX installs CPU-only. For a GPU, install the CUDA build of JAX. `pixi install -e gpu`
does this.

Two JAX settings matter:

- Enable float64 with `jax.config.update("jax_enable_x64", True)`. Evidence estimates
  are more accurate with it, and the low-rank metric needs it.
- On a GPU in float32, also set
  `jax.config.update("jax_default_matmul_precision", "highest")`. TF32 matrix products
  biased every sampler on an ill-conditioned target.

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

The evidence samplers temper the likelihood:

- The model's latent `sample` sites are the prior.
- Observed sites and `numpyro.factor` sites are the likelihood.

Put every prior in a `sample` site.

`progress_bar=True` shows tqdm bars on `ChEES` and `TemperedSMC` without changing the
draws.

## Choosing a sampler

| Need | Sampler |
|---|---|
| An evidence or Bayes factor from a dense ladder, with forward and backward sweeps | `ThermodynamicIntegration` |
| Posterior draws from many chains on a GPU, or cheap gradients on a CPU | `ChEES` |
| The same, when gradients dominate the cost | `AdjustedMCLMC` |
| The evidence, a Bayes factor, or a posterior with several modes | `TemperedSMC` |
| A second evidence estimate by a different method | `NestedSampling` |
| A heavy likelihood on a CPU | NumPyro NUTS with parallel chains |

## ThermodynamicIntegration

<details>
<summary>How a run works, the estimates, ladders, Bayes factors, rounds, and chunked sweeps</summary>

`ThermodynamicIntegration` follows Malnati, Kralj & Olum,
[*Adaptive Model-Switch Thermodynamic Integration: A Bayes Factor Estimator*](https://arxiv.org/abs/2610.24354)
(arXiv:2610.24354).

```python
from numpyro_blackjax import ThermodynamicIntegration

ti = ThermodynamicIntegration(model, num_chains=64, ladder=2000)
result = ti.run(jax.random.key(0), y)
result.log_Z, result.log_Z_err  # the TI estimate
result.estimates  # {"ti", "ais", "bar"}, each a (value, error) pair
result.gap  # downward minus upward TI
```

### How a run works

1. Pilot ChEES warmups at a few fixed $\beta$ (`tune`) set the HMC step size, diagonal
   metric, and trajectory length. The settings are interpolated between pilots.
2. Half the chains go up the ladder and half come down, with one HMC transition per
   rung.
3. The result reports three estimates from the same sweep.

### Estimates and diagnostics

- `ti`, [thermodynamic integration](https://en.wikipedia.org/wiki/Thermodynamic_integration),
  is the mean of the upward and downward per-chain integrals. It is `result.log_Z`.
- `ais`, annealed importance sampling ([Neal 2001](https://arxiv.org/abs/physics/9803008)),
  uses the upward chains' log weights.
- `bar`, [Bennett's acceptance ratio](https://en.wikipedia.org/wiki/Bennett_acceptance_ratio),
  uses both directions' log weights.
- `gap` is downward minus upward TI. A gap many errors wide means the chains lag behind
  $\beta$ (thermic lag). Use more rungs.

A run warns (`RuntimeWarning`) if the mean HMC acceptance of either direction falls below
0.1 at any rung. Chains that stop accepting freeze, and frozen chains can bias every
estimate. The warning gives the $\beta$ range; add pilots there with `pilot_betas`.

The `ti` error depends on the number of chains; `result.ti_error_method` names it.

- With two or more chains per direction (`"chains"`), it comes from the spread of the
  per-chain integrals. With few chains it rests on few degrees of freedom: use at least 16
  chains (8 per direction), and on a GPU 256 or more, with about $10^4$ rungs.
- With one chain per direction (`num_chains=2`, `"groups"`), it is the paper's error
  (Sec. 5.1-5.2): the spread of $\Delta$ in 10 groups of consecutive rungs along each
  sweep. This setup suits a CPU, with about $10^5$ rungs. On the toy model and the 20-D
  Gaussian of `tests/test_ti.py` it was calibrated or slightly conservative from 4000 to
  $10^5$ rungs (`benchmarks/results/2026-12-11_ti-paper-rungs-*`).
- Neither includes lag bias. Check `gap` for that.

Compare `bar` with `log_Z`. On the 20-D Gaussian of `tests/test_ti.py`, with 64 chains
and 16 seeds per setting (`benchmarks/results/2026-12-11_ti-lag-rerun`):

- On 250 linear rungs, TI was 0.56 ± 0.20 below the truth at the tuned trajectory length
  and 1.97 ± 0.61 below with 16 times longer trajectories. BAR was within 2 standard
  errors of the truth.
- On 1000 linear rungs, TI was 0.08 to 0.19 below the truth (−0.16 ± 0.06 at the tuned
  length), while BAR's bias was consistent with zero.
- From 4000 linear rungs, or 250 rungs of a power ladder (`ladder_power(n, 0.3)`), both
  were within 0.1 of the truth.

### The ladder

`ladder` is a number of rungs or your own array of $\beta$ values.

- An array must be 1-D, with at least 2 rungs. It must start at exactly 0, end at
  exactly 1, and be strictly increasing; otherwise `ThermodynamicIntegration` raises
  `ValueError`. `ladder_linear`, `ladder_power`, and `ladder_sigmoid` build common
  ladders, but any array that meets these conditions works.
- A number of rungs is adaptive by default. `run` sweeps a linear ladder of
  `first_rungs` rungs (250, clipped to `ladder`), places `ladder` rungs with
  `neyman_ladder`, and sweeps those with the same tuning. It returns the second round,
  with the first in `result.first_round`.
- An array ladder is swept as given, with no adaptive first round.
- `adapt=False` gives one sweep on the linear ladder.

`neyman_ladder` makes the rung density proportional to the standard deviation of the
integrand, as in [Neyman allocation](https://en.wikipedia.org/wiki/Neyman_allocation). It
estimates that standard deviation in 10 groups of consecutive rungs, pooling all chains
and both directions. The paper's 1000-rung pilot also had 10 groups, of 100 rungs each;
the default 250-rung first round gives groups of 25 rungs. A floor keeps every region at
least 0.1 of the mean density.

On the same 20-D Gaussian (`benchmarks/results/2026-12-11_ti-neyman-rerun`, 16 seeds):

| Ladder | TI bias | TI spread over seeds | Gap |
|---|---|---|---|
| 250 linear rungs, then 1000 Neyman rungs (the default) | -0.04 ± 0.04 | 0.18 | 1.7 |
| 1000 linear rungs | -0.01 ± 0.07 | 0.28 | 5.3 |

### Bayes factors

Pass `reference=` to integrate from a reference model to the model:

```python
ti = ThermodynamicIntegration(model_b, reference=model_a, num_chains=64, ladder=2000)
result = ti.run(jax.random.key(0), data)  # no init: starts from model_a's prior
result.log_Z  # log(Z_b / Z_a)
result.estimates["bar"]  # should agree with log_Z
```

The reference model receives the model's arguments. If it takes different ones, pass
`reference_args=` and `reference_kwargs=`.

The chains can start in one of two ways:

- Pass `init=` draws from the reference posterior, as for `TemperedSMC`.
- Leave out `init`. The first pilot, at $\beta = 0$ (the reference posterior), then
  starts from the reference's prior and adapts there. No separate run on the reference
  is needed.

The two models may have different latent sites, as for `TemperedSMC` paths (see
[TemperedSMC](#temperedsmc)).

### Reusing a tuning

`run(key, ..., tuning=ti.tune(key0, ...))` reuses a tuning. The tuning is a NamedTuple of
arrays, so it can be pickled.

`run` raises `ValueError` if the integrand is not finite at a rung.

### Refining the ladder over rounds

To place rungs where they help, refine the ladder over rounds (Malnati et al. Sec. 3.4):

```python
from numpyro_blackjax import neyman_ladder

results = ti.run_rounds(jax.random.key(0), y, rounds=(10000, 100000))
results[-1].log_Z  # the last round is the answer
ladder = neyman_ladder(results[0], 10000)  # the same step, for your own loop
```

- Round 1 runs on the sampler's own ladder: linear for a number of rungs, without the
  adaptive default.
- `rounds` gives the sizes of the later rounds.
- Rounds share one tuning and are not combined.

### Long sweeps in chunks

A long sweep can run in chunks and resume after an interruption:

```python
step = ti.sweep_fn(y)  # compiles once; holds the model arguments
state = ti.init_sweep(key, y, tuning=tuning)
while int(state.step) < len(ti.betas):
    state = step(state, 10_000)  # pickle `state` between chunks
result = ti.finish_sweep(state, y)  # ti.run(key, y, tuning=tuning) with adapt=False
```

- The chunk API sweeps `ti.betas` as given, with no adaptive first round.
- The state holds arrays only, including the ladder and the tuning.
- After a resume in a new process, make a new `step` with the same model arguments.

</details>

## ChEES

<details>
<summary>Benchmarks, warmup, options, number of chains, and compilation time</summary>

All chains run the same number of leapfrog steps per transition, so thousands of chains
run as one batched computation.

On four CPU benchmark targets (5 to 204 dimensions, 64 chains, 3 seeds), compared with
NumPyro NUTS with either warmup, ChEES (`benchmarks/results/2026-11-26_chees-warmups-cpu`):

- needed 1.4 to 5 times fewer sampling gradients per effective sample;
- returned 2 to 40 times more effective samples per second.

### Warmup

The warmup has two phases:

1. Each chain tunes its own step size and diagonal metric. This phase extends itself
   while any chain is far behind the others in log density or needs a much smaller step
   size.
2. The chains share one step size, trajectory length, and metric. The metric is the
   within-chain variance averaged over chains, so the spread between unconverged chains
   does not widen it.

Blackjax's own ChEES warmup shares the step size and pools the metric from the start.
From a dispersed start on hierarchical models, that gave step sizes 100 to 10,000 times
too small. `warmup="blackjax"` runs Blackjax's warmup instead.

The default warmup costs more on easy targets and pays off on hard ones:

- On the four CPU targets, which start well and converge easily, it cost 1.5 to 3.2
  times more gradients per effective sample than `warmup="blackjax"` once warmup is
  counted, and up to 4 times the wall time.
- It converged from a uniform start on 458- and 4298-dimensional pulsar-timing models
  where `warmup="blackjax"` did not. Those runs were local tests and are not in this
  repository.

### Options

- `init="advi"` (default) starts the chains from draws of an `AutoDiagonalNormal` guide
  fitted by SVI. Other choices are `"uniform"`, `"prior"`, `"pathfinder"`, any NumPyro
  autoguide, or a previous result.
- `superchains=K` starts the chains in K groups that share a starting point. Use it for
  nested R-hat (Margossian et al. 2024) when each chain has few draws:
  `arviz.rhat_nested(result.get_samples(group_by_chain=True),
  superchain_ids=result.superchain_ids)`.
- `restart_outliers` handles stuck chains. ChEES flags a chain whose log density ends a
  warmup phase more than 20 robust standard deviations below the median.
  - `"frozen"` (default) moves a flagged chain onto a healthy one if the chain also
    stopped accepting moves.
  - `True` moves every flagged chain.
  - `False` moves none.

### Number of chains

Size the number of chains to the hardware:

- A cheap model fills a GPU at about 1024 to 4096 chains.
- A heavy likelihood may fill it at 64.
- Measure gradients per second against the number of chains, and stop where it levels
  off.

With 4096 chains on a GPU and 100 draws per chain, ChEES with Blackjax's warmup returned 6
to 32 times more effective samples per second than NUTS with 20 parallel CPU chains. This
was measured before the per-chain warmup became the default and has not been rerun. For a
heavy model on a CPU, NUTS was faster.

### Compilation time

If compilation dominates the run time, a persistent compilation cache lets repeat runs
skip it:

```sh
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5
```

On a GPU, `XLA_FLAGS=--xla_gpu_autotune_level=0` also skips 2 to 3 s of autotuning for
each new matrix shape.

</details>

## AdjustedMCLMC

<details>
<summary>What it shares between chains and how it compares with ChEES</summary>

`AdjustedMCLMC` runs Blackjax's `adjusted_mclmc_dynamic` kernel on many chains.

- The chains share one step size and diagonal metric.
- A pilot run sets the trajectory length.
- It returns an `MCMCResult`, like ChEES.
- It needs at least two latent dimensions.

On the benchmarks it needed 1.4 to 1.8 times fewer gradients per effective sample than
ChEES. Each chain draws its own number of steps, though, and vectorised chains wait for
the longest. It was up to 7 times slower than ChEES per second on small models.

</details>

## TemperedSMC

<details>
<summary>The move, Bayes factors between models, and limits</summary>

At each temperature `TemperedSMC` reweights, resamples, tunes an HMC move on the
particles, and moves them. The final particles are equally weighted.

### The move

`mutation=hmc_mutation(...)` sets the move. The default is `hmc_mutation()`.

- Its first argument sets the HMC metric: `"fisher_diag"` (default), `"score_diag"`,
  `"variance_diag"`, `"dense"`, `geometry.fisher_low_rank(rank)`,
  `geometry.block(sites)`, or a function `(positions, grads) -> inverse_mass_matrix`.
- `num_mcmc_steps` sets the HMC sweeps per temperature (default 5).
- `global_move` adds an independence Metropolis-Hastings move with a Gaussian mixture
  fitted to the particles. It moves particles between separated modes. On the mixture
  benchmarks it brought mode-weight errors down to those of i.i.d. sampling.
  - `"auto"` (default) uses it over all sites up to 32 dimensions.
  - Above that, pass `gmm_move(sites=[...])` with the multimodal sites.
- `gmm_move(proposal=IndependenceProposal(sample, log_prob))` mixes your own proposal
  into the global move, for example one built from a cheap approximation of the
  likelihood.
- A `kernels.Mutation(init, apply)` of your own replaces HMC altogether.

### Bayes factors

To compute a Bayes factor, temper from one model to the other:

```python
first = TemperedSMC(model_a, num_particles=2048).run(key1, data)
path = TemperedSMC(model_b, reference=model_a, init=first, num_particles=2048).run(
    key2, data
)
path.log_Z  # log(Z_b / Z_a)
```

The two models need not have the same latent sites:

- A latent site in both models must have the same shape and support in each.
- The models may differ in their other sites. The path then runs over the union of the
  sites, and each model's density gains the prior of the sites only the other model has.
- Starting points from the reference lack the sites only the model has. Those are drawn
  from the model's prior given the other sites.
- A prior written as `numpyro.factor` counts as likelihood and is not carried over, so
  write such priors as `sample` sites.

`init` also accepts an `MCMCResult` or a `NestedSamplingResult` of the reference model.

On the nested Gaussian models in `tests/test_paths.py`, the direct path's scatter between
runs was under half that of the difference of two separate evidences.

### Limits

Tempering cannot keep a mode whose share of the tempered posterior becomes tiny at
intermediate temperatures. Take two equally weighted modes in 10 dimensions, one 3 times
wider than the other. Early in the path the narrow mode holds about $3^{-10}$ of the mass,
and every run loses it.

Agreement between independent runs cannot detect a mode that every run missed.

</details>

## NestedSampling

<details>
<summary>Usage and how it compares with TemperedSMC</summary>

```python
from numpyro_blackjax import NestedSampling

result = NestedSampling(model, num_live=1000).run(jax.random.key(0), y)
result.log_Z, result.log_Z_err
samples = result.get_samples(jax.random.key(1), 4000)  # resampled, constrained
```

Every prior must be proper.

On the two-mode benchmarks (`benchmarks/results/nested_sampling.txt`), the log Z scatter
between runs was 0.05 to 0.40, against 0.03 to 0.05 for `TemperedSMC` with the global
move. Use it as an independent check.

</details>

## ArviZ

<details>
<summary>Converting results to an ArviZ DataTree</summary>

Every result except `TIResult` converts to an ArviZ `DataTree` through
`arviz.from_numpyro`, with every keyword it takes. `TIResult` holds no posterior draws.

```python
import arviz as az

result = ChEES(model, num_chains=64, extra_fields=("lp",)).run(jax.random.key(0), y)
tree = az.from_numpyro(result.to_arviz_adapter(), log_likelihood=True)
```

The `sample_stats` group holds `acceptance_rate`, `diverging`, and `n_steps`. As in
NumPyro, other per-draw stats are recorded only on request. `extra_fields=("lp",)` adds
`lp`, the log posterior density up to a constant in unconstrained space. It includes the
log-Jacobian of the constraining transforms.

The other results convert like this:

- `TemperedSMCResult.to_arviz_adapter(run=None)` gives the pooled particles, or one
  run's, on a single `sample` dim. It raises `ValueError` if a selected run stopped at
  `max_steps`.
- `NestedSamplingResult.to_arviz_adapter(rng_key, num_samples)` resamples the points by
  weight once and gives them as one chain, as NumPyro's jaxns sampler does with
  `get_samples(..., group_by_chain=True)`. Repeated points are exact copies, so ArviZ's
  effective sample size overstates the information in them.

</details>

## Examples and benchmarks

- `examples/` has short scripts: ChEES on eight schools, TemperedSMC on a mixture, a
  Bayes factor between two models by TemperedSMC and ThermodynamicIntegration against
  the exact answer, and nested sampling against SMC. Run them
  with `pixi run python examples/<name>.py`.
- `examples/pta/hd_bayes_factor.py` computes the log Bayes factor of Hellings-Downs
  correlations against CURN from model-switch `ThermodynamicIntegration`, with
  Discovery. It runs in the `discovery` pixi environment, which installs upstream
  Discovery from git. See `examples/pta/README.md`.
- `benchmarks/` has the benchmark scripts, and `benchmarks/results/` their output.

## License

Apache-2.0.
