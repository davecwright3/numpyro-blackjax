"""Pieces shared by the ensemble MCMC samplers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from numpyro_blackjax_samplers._init import initial_particles
from numpyro_blackjax_samplers.model import CompiledModel, compile_model


def compile_for_mcmc(
    model: Callable, model_args: tuple, model_kwargs: dict, prior_factor_sites: tuple
) -> tuple[CompiledModel, Callable]:
    """The compiled model and its log posterior density in unconstrained space.

    The density is ``tempered_logdensity_fn(x, 1)``: one pass through the
    model, with non-finite likelihoods replaced by a large negative number so
    that a bad region is a rejection, not a NaN that poisons the adaptation.
    """
    compiled = compile_model(
        model, model_args, model_kwargs, prior_factor_sites=prior_factor_sites
    )

    def logdensity_fn(position):
        return compiled.tempered_logdensity_fn(position, 1.0)

    return compiled, logdensity_fn


def flatten_if_needed(
    compiled: CompiledModel, logdensity_fn: Callable, positions: Any, force: bool = False
):
    """Work around Blackjax's ensemble adaptations (ChEES, MEADS), which
    assume every position leaf is at most a vector per chain: with a site of
    two or more dimensions per chain, ``chees_adaptation`` fails to broadcast
    (seen on a pulsar-timing model, leaf (1024, 67, k)). Such models are run
    on one flat vector per chain; others unchanged, so their random streams
    and results stay as they were. ``force`` flattens every model.

    Returns ``(logdensity_fn, positions, unflatten_draws)`` where
    ``unflatten_draws`` maps leaves ``(chains, samples, D)`` back to sites."""
    if not force and all(jnp.ndim(x) <= 1 for x in jax.tree.leaves(compiled.prototype)):
        return logdensity_fn, positions, lambda draws: draws
    _, unravel = ravel_pytree(compiled.prototype)
    flat = jax.vmap(lambda p: ravel_pytree(p)[0])(positions)

    def flat_logdensity(x):
        return logdensity_fn(unravel(x))

    def unflatten_draws(draws):
        return jax.vmap(jax.vmap(unravel))(draws)

    return flat_logdensity, flat, unflatten_draws


def outlier_chains(logdensity: jax.Array, threshold: float) -> jax.Array:
    """Chains whose log density is more than ``threshold`` robust standard
    deviations (1.4826 x median absolute deviation, at least 1 nat) below the
    median over chains: far out of the bulk, e.g. stuck where the step size
    tuned for the others cannot move them. A genuine second mode sits within
    tens of nats of the main one and is not flagged at the default threshold.
    Non-finite log densities are flagged too."""
    finite = jnp.isfinite(logdensity)
    median = jnp.nanmedian(jnp.where(finite, logdensity, jnp.nan))
    scale = jnp.maximum(
        1.4826 * jnp.nanmedian(jnp.abs(jnp.where(finite, logdensity, jnp.nan) - median)), 1.0
    )
    return ~finite | (logdensity < median - threshold * scale)


def restart_outliers(
    rng_key: jax.Array, positions: Any, flagged: jax.Array, superchain_size: int | None
) -> tuple[Any, jax.Array]:
    """Move flagged chains onto copies of randomly chosen unflagged chains.

    With superchains, a superchain with any flagged chain is restarted as a
    whole, all its chains at one healthy chain's position, so it again shares
    a starting point. Nothing changes unless more than half the chains are
    healthy. Returns the new positions and the mask of restarted chains."""
    n = flagged.shape[0]
    if superchain_size is not None:
        groups = flagged.reshape(-1, superchain_size).any(axis=1)
        restart = jnp.repeat(groups, superchain_size)
    else:
        groups, restart = flagged, flagged
    healthy = ~restart
    restart = restart & (healthy.sum() > n // 2)
    # one source chain per group, drawn among the healthy chains
    sources = jax.random.choice(
        rng_key, n, (groups.shape[0],), p=healthy / jnp.maximum(healthy.sum(), 1)
    )
    if superchain_size is not None:
        sources = jnp.repeat(sources, superchain_size)
    new = jax.tree.map(
        lambda x: jnp.where(
            restart.reshape((n,) + (1,) * (x.ndim - 1)), x[sources], x
        ),
        positions,
    )
    return new, restart


def check_superchains(num_chains: int, superchains: int | None) -> int | None:
    """Validate ``superchains``; return the number of chains per superchain."""
    if superchains is None:
        return None
    if superchains < 2 or num_chains % superchains or num_chains // superchains < 2:
        raise ValueError(
            f"superchains ({superchains}) must be at least 2 and divide num_chains "
            f"({num_chains}) into groups of at least 2 chains."
        )
    return num_chains // superchains


PATHFINDER_MAX_PATHS = 8  # default number of paths without superchains
PATHFINDER_MAXITER = 100
PATHFINDER_ELBO_SAMPLES = 32
PATHFINDER_BATCH = 8  # paths run at once, and ELBO entries / evaluations per batch
# Blackjax's L-BFGS stops when |f_k - f_{k+1}| / max(|f_k|, |f_{k+1}|, 1) < ftol:
# relative, so its default 1e-5 stops a model with log density ~8e6 while each
# step still gains ~80 nats (67-pulsar PTA: 3-7 of 100 iterations, chains 60
# posterior sds out). A tiny ftol leaves maxiter / gtol to decide.
PATHFINDER_FTOL = 1e-12


def pathfinder_positions(
    compiled: CompiledModel,
    logdensity_fn: Callable | None,
    rng_key: jax.Array,
    num_points: int,
    num_paths: int,
) -> Any:
    """``num_points`` starting points from ``num_paths`` independent Pathfinder
    runs (Zhang et al. 2022), each from a uniform(-2, 2) start; point i is a
    draw from path ``i % num_paths``'s Gaussian approximation. A point whose
    log density is not finite falls back to its path's uniform start.

    Pathfinder is an L-BFGS run that keeps the best Gaussian approximation
    along its path: a few hundred gradients per path. Its draws put the chains
    near the posterior from the start, so the adaptation estimates the mass
    matrix from settled chains."""
    from blackjax.vi import pathfinder

    if logdensity_fn is None:
        raise ValueError("init='pathfinder' needs the log density.")
    start_key, path_key, draw_key = jax.random.split(rng_key, 3)
    starts = starting_positions(compiled, "uniform", start_key, num_paths)
    _, unravel = ravel_pytree(compiled.prototype)
    flat_starts = jax.vmap(lambda p: ravel_pytree(p)[0])(starts)

    def flat_logdensity(x):
        return logdensity_fn(unravel(x))

    def one_path(args):
        key, x0 = args
        state, _ = pathfinder.approximate(
            key, flat_logdensity, x0, num_samples=PATHFINDER_ELBO_SAMPLES,
            maxiter=PATHFINDER_MAXITER, batch_size=PATHFINDER_BATCH,
            ftol=PATHFINDER_FTOL,
        )
        return state

    @jax.jit
    def run(path_key, draw_key, flat_starts):
        states = jax.lax.map(
            one_path, (jax.random.split(path_key, num_paths), flat_starts),
            batch_size=PATHFINDER_BATCH,
        )
        path = jnp.arange(num_points) % num_paths

        def draw(key, i):
            x, _ = pathfinder.sample(key, jax.tree.map(lambda a: a[i], states))
            return x

        x = jax.vmap(draw)(jax.random.split(draw_key, num_points), path)
        ok = jnp.isfinite(jax.lax.map(flat_logdensity, x, batch_size=PATHFINDER_BATCH))
        ok &= jnp.all(jnp.isfinite(x), axis=1)
        return jnp.where(ok[:, None], x, flat_starts[path])

    return jax.vmap(unravel)(run(path_key, draw_key, flat_starts))


ADVI_STEPS = 2000
ADVI_SAMPLES = 8  # Monte Carlo draws per ELBO gradient
ADVI_LEARNING_RATE = 0.01
ADVI_INITIAL_SCALE = 0.1


def advi_positions(
    compiled: CompiledModel,
    logdensity_fn: Callable | None,
    rng_key: jax.Array,
    num_points: int,
) -> Any:
    """``num_points`` draws from a mean-field Gaussian fitted to the posterior
    in unconstrained space by maximising the ELBO (ADVI, Kucukelbir et al.
    2017): Adam, ``ADVI_STEPS`` steps of ``ADVI_SAMPLES`` reparameterised
    draws, from a uniform(-2, 2) mean and sd ``ADVI_INITIAL_SCALE``.

    Unlike the mode (MAP, Pathfinder), the ELBO's entropy term keeps the fit
    out of narrow high-density regions such as a hierarchical funnel's neck.
    The fit is typically too narrow, so the draws are less dispersed than the
    posterior: r_hat is then a weaker check. A draw whose log density is not
    finite is replaced by the fitted mean."""
    import optax

    if logdensity_fn is None:
        raise ValueError("init='advi' needs the log density.")
    start_key, fit_key, draw_key = jax.random.split(rng_key, 3)
    _, unravel = ravel_pytree(compiled.prototype)
    start = jax.vmap(lambda p: ravel_pytree(p)[0])(
        starting_positions(compiled, "uniform", start_key, 1)
    )[0]

    def flat_logdensity(x):
        return logdensity_fn(unravel(x))

    def negative_elbo(params, key):
        mean, log_sd = params
        eps = jax.random.normal(key, (ADVI_SAMPLES,) + mean.shape)
        lp = jax.vmap(flat_logdensity)(mean + jnp.exp(log_sd) * eps)
        return -(jnp.mean(lp) + jnp.sum(log_sd))

    optimizer = optax.adam(ADVI_LEARNING_RATE)

    @jax.jit
    def run(fit_key, draw_key, start):
        params = (start, jnp.full_like(start, jnp.log(ADVI_INITIAL_SCALE)))

        def step(carry, key):
            params, opt_state = carry
            loss, grads = jax.value_and_grad(negative_elbo)(params, key)
            finite = jnp.isfinite(loss) & jax.tree.reduce(
                jnp.logical_and, jax.tree.map(lambda g: jnp.all(jnp.isfinite(g)), grads)
            )
            updates, new_state = optimizer.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            # skip a step whose Monte Carlo estimate hit a non-finite density
            keep = lambda new, old: jnp.where(finite, new, old)
            return (jax.tree.map(keep, new_params, params),
                    jax.tree.map(keep, new_state, opt_state)), loss

        (params, _), _ = jax.lax.scan(
            step, (params, optimizer.init(params)), jax.random.split(fit_key, ADVI_STEPS)
        )
        mean, log_sd = params
        x = mean + jnp.exp(log_sd) * jax.random.normal(draw_key, (num_points,) + mean.shape)
        ok = jnp.isfinite(jax.vmap(flat_logdensity)(x)) & jnp.all(jnp.isfinite(x), axis=1)
        return jnp.where(ok[:, None], x, mean)

    return jax.vmap(unravel)(run(fit_key, draw_key, start))


def starting_positions(
    compiled: CompiledModel,
    init: Any,
    rng_key: jax.Array,
    num_chains: int,
    superchains: int | None = None,
    logdensity_fn: Callable | None = None,
) -> Any:
    """Starting positions, leaves ``(num_chains, ...)``; see the samplers' ``init``.

    With ``superchains=K``, K points are drawn and chains ``k*M .. (k+1)*M - 1``
    all start at point k (M = num_chains // K), the layout nested R-hat needs.
    ``init="pathfinder"`` needs ``logdensity_fn``; with superchains each
    superchain's point comes from its own path.
    """
    if isinstance(init, str) and init in ("pathfinder", "advi") and logdensity_fn is None:
        raise ValueError(f"init={init!r} needs the log density.")
    if superchains is not None:
        size = num_chains // superchains
        if isinstance(init, str) and init == "pathfinder":
            points = pathfinder_positions(
                compiled, logdensity_fn, rng_key, superchains, superchains
            )
        elif isinstance(init, str) and init == "advi":
            points = advi_positions(compiled, logdensity_fn, rng_key, superchains)
        else:
            points = starting_positions(compiled, init, rng_key, superchains)
        return jax.tree.map(lambda x: jnp.repeat(x, size, axis=0), points)
    if isinstance(init, str) and init == "pathfinder":
        return pathfinder_positions(
            compiled, logdensity_fn, rng_key, num_chains,
            min(num_chains, PATHFINDER_MAX_PATHS),
        )
    if isinstance(init, str) and init == "advi":
        return advi_positions(compiled, logdensity_fn, rng_key, num_chains)
    if isinstance(init, str):
        if init == "uniform":
            leaves, treedef = jax.tree.flatten(compiled.prototype)
            keys = jax.random.split(rng_key, len(leaves))
            draws = [
                jax.random.uniform(
                    k, (num_chains,) + jnp.shape(x), jnp.result_type(x), -2.0, 2.0
                )
                for k, x in zip(keys, leaves)
            ]
            return jax.tree.unflatten(treedef, draws)
        if init == "prior":
            return compiled.sample_prior(rng_key, num_chains)
        raise ValueError(
            f"init must be 'uniform', 'prior', 'pathfinder', 'advi', a result or a dict; got {init!r}."
        )
    return jax.tree.map(lambda x: x[0], initial_particles(init, rng_key, 1, num_chains))


def sample_chains(
    rng_key: jax.Array,
    step_fn: Callable,
    states: Any,
    num_samples: int,
    thinning: int,
) -> tuple[Any, tuple]:
    """Run all chains with a fixed kernel; keep every ``thinning``-th state.

    Returns the final states and, with leading axes ``(num_chains,
    num_samples)``: positions, mean acceptance rate, any-divergent flag and
    total leapfrog steps of the transitions behind each kept draw.
    """
    num_chains = jax.tree.leaves(states.position)[0].shape[0]

    def transition(states, key):
        states, info = jax.vmap(step_fn)(jax.random.split(key, num_chains), states)
        steps = getattr(info, "num_integration_steps", None)
        steps = jnp.ones(num_chains, jnp.int32) if steps is None else steps
        return states, (info.acceptance_rate, info.is_divergent, steps)

    def draw(states, key):
        states, (accept, divergent, steps) = jax.lax.scan(
            transition, states, jax.random.split(key, thinning)
        )
        return states, (states.position, accept.mean(0), divergent.any(0), steps.sum(0))

    states, (positions, accept, divergent, steps) = jax.lax.scan(
        draw, states, jax.random.split(rng_key, num_samples)
    )

    def chains_first(x):
        return jnp.swapaxes(x, 0, 1)

    return states, (
        jax.tree.map(chains_first, positions),
        chains_first(accept),
        chains_first(divergent),
        chains_first(steps),
    )
