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

    The density is ``tempered_logdensity_fn(x, 1)``, which makes one pass
    through the model. It replaces a non-finite likelihood with a large
    negative number, so a proposal into a bad region is rejected instead of
    putting a NaN into the adaptation.
    """
    compiled = compile_model(
        model, model_args, model_kwargs, prior_factor_sites=prior_factor_sites
    )

    def logdensity_fn(position):
        return compiled.tempered_logdensity_fn(position, 1.0)

    return compiled, logdensity_fn


def flatten_if_needed(
    compiled: CompiledModel,
    logdensity_fn: Callable,
    positions: Any,
    force: bool = False,
):
    """Flatten positions to one vector per chain when Blackjax needs it.

    Blackjax's ChEES adaptation assumes every position leaf is at most a
    vector per chain. With a site of two or more dimensions per chain,
    ``chees_adaptation`` fails to broadcast. This function runs such models on
    one flat vector per chain. Other models are left unchanged, so their
    random streams and results do not change. ``force=True`` flattens every
    model.

    Returns ``(logdensity_fn, positions, unflatten_draws)``.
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
    """Flag chains far below the median log density over chains.

    A chain is flagged when its log density is more than ``threshold``
    robust standard deviations below the median over chains. The robust
    standard deviation is 1.4826 times the median absolute deviation, and at
    least 1 nat. Chains with a non-finite log density are flagged too. A
    flagged chain is far out of the bulk, for example stuck where the step
    size tuned for the other chains cannot move it. A chain within
    ``threshold`` nats of the median is never flagged, so a second mode that
    close to the bulk is kept."""
    finite = jnp.isfinite(logdensity)
    median = jnp.nanmedian(jnp.where(finite, logdensity, jnp.nan))
    scale = jnp.maximum(
        1.4826
        * jnp.nanmedian(jnp.abs(jnp.where(finite, logdensity, jnp.nan) - median)),
        1.0,
    )
    return ~finite | (logdensity < median - threshold * scale)


def restart_outliers(
    rng_key: jax.Array, positions: Any, flagged: jax.Array, superchain_size: int | None
) -> tuple[Any, jax.Array]:
    """Move flagged chains onto copies of randomly chosen unflagged chains.

    With superchains, a superchain with any flagged chain is restarted as a
    whole. All its chains move to one healthy chain's position, so they again
    share a starting point. Nothing changes unless more than half the chains
    are healthy. Returns the new positions and the mask of restarted chains."""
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
        lambda x: jnp.where(restart.reshape((n,) + (1,) * (x.ndim - 1)), x[sources], x),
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
# Blackjax's L-BFGS stops when |f_k - f_{k+1}| / max(|f_k|, |f_{k+1}|, 1) < ftol.
# The test is relative, so the default 1e-5 stops a model with log density about
# 8e6 while each step still gains about 80 nats. On one such model it stopped after
# 3 to 7 of 100 iterations, with chains 60 posterior sds out. A tiny ftol leaves
# maxiter and gtol to decide when to stop.
PATHFINDER_FTOL = 1e-12


def pathfinder_positions(
    compiled: CompiledModel,
    logdensity_fn: Callable | None,
    rng_key: jax.Array,
    num_points: int,
    num_paths: int,
) -> Any:
    """Draw ``num_points`` starting points from ``num_paths`` Pathfinder runs.

    The runs (Zhang et al. 2022) are independent, each from a uniform(-2, 2)
    start. Point i is a draw from the Gaussian approximation of path
    ``i % num_paths``. A point with a non-finite log density falls back to
    the uniform start of its path.

    Pathfinder is an L-BFGS run that keeps the best Gaussian approximation
    along its path, for a few hundred gradients per path. Its draws put the
    chains near the posterior from the start, so the adaptation estimates the
    mass matrix from settled chains."""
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
            key,
            flat_logdensity,
            x0,
            num_samples=PATHFINDER_ELBO_SAMPLES,
            maxiter=PATHFINDER_MAXITER,
            batch_size=PATHFINDER_BATCH,
            ftol=PATHFINDER_FTOL,
        )
        return state

    @jax.jit
    def run(path_key, draw_key, flat_starts):
        states = jax.lax.map(
            one_path,
            (jax.random.split(path_key, num_paths), flat_starts),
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


SVI_STEPS = 5000
SVI_PARTICLES = 8  # Monte Carlo draws per ELBO gradient
SVI_LEARNING_RATE = 0.01


def svi_positions(
    model_call: tuple[Callable, tuple, dict],
    guide: Any,
    compiled: CompiledModel,
    logdensity_fn: Callable,
    rng_key: jax.Array,
    num_points: int,
) -> Any:
    """Draw ``num_points`` unconstrained points from an autoguide fitted by SVI.

    The fit runs Adam on the ELBO for ``SVI_STEPS`` steps of
    ``SVI_PARTICLES`` draws each, and skips steps with a non-finite loss.

    ``guide`` is a NumPyro autoguide class, called as ``guide(model)``, or an
    autoguide instance. ``"advi"`` means ``AutoDiagonalNormal``, which is
    mean-field ADVI (Kucukelbir et al. 2017). MAP and Pathfinder find the
    mode. The ELBO's entropy term instead keeps the fit out of narrow
    high-density regions, such as the neck of a hierarchical funnel. The fit
    may be narrower than the posterior. Its draws are then less dispersed
    than posterior draws, and ``r_hat`` is a weaker check. A draw with a
    non-finite log density is replaced by the guide's median."""
    import optax
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoDiagonalNormal
    from numpyro.infer.util import unconstrain_fn

    model, model_args, model_kwargs = model_call
    if isinstance(guide, str):
        guide = AutoDiagonalNormal
    if isinstance(guide, type):
        guide = guide(model)
    fit_key, draw_key = jax.random.split(rng_key)
    svi = SVI(model, guide, optax.adam(SVI_LEARNING_RATE), Trace_ELBO(SVI_PARTICLES))
    params = svi.run(
        fit_key,
        SVI_STEPS,
        *model_args,
        progress_bar=False,
        stable_update=True,
        **model_kwargs,
    ).params
    latent = list(compiled.prototype)

    def unconstrain(values):
        return unconstrain_fn(
            model, model_args, model_kwargs, {k: values[k] for k in latent}
        )

    draws = guide.sample_posterior(draw_key, params, sample_shape=(num_points,))
    x = jax.vmap(unconstrain)({k: draws[k] for k in latent})
    center = unconstrain(guide.median(params))
    ok = jnp.isfinite(jax.vmap(logdensity_fn)(x))
    ok &= jnp.all(
        jnp.stack(
            [
                jnp.all(jnp.isfinite(v.reshape(num_points, -1)), 1)
                for v in jax.tree.leaves(x)
            ]
        ),
        0,
    )
    return jax.tree.map(
        lambda v, c: jnp.where(ok.reshape((-1,) + (1,) * (v.ndim - 1)), v, c), x, center
    )


def _is_svi_init(init: Any) -> bool:
    """``"advi"``, or a NumPyro autoguide class or instance."""
    from numpyro.infer.autoguide import AutoGuide

    if isinstance(init, str):
        return init == "advi"
    return isinstance(init, AutoGuide) or (
        isinstance(init, type) and issubclass(init, AutoGuide)
    )


def starting_positions(
    compiled: CompiledModel,
    init: Any,
    rng_key: jax.Array,
    num_chains: int,
    superchains: int | None = None,
    logdensity_fn: Callable | None = None,
    model_call: tuple[Callable, tuple, dict] | None = None,
) -> Any:
    """Starting positions with leaves ``(num_chains, ...)``.

    See the samplers' ``init`` parameter for the choices. With
    ``superchains=K``, K points are drawn. With M = num_chains // K, chains
    ``k*M .. (k+1)*M - 1`` all start at point k, the layout nested R-hat
    needs. ``init="pathfinder"`` needs ``logdensity_fn``. With superchains,
    each superchain's point comes from its own path. ``"advi"`` and
    autoguides need ``logdensity_fn`` and ``model_call``, or this function
    raises ``ValueError``.
    """
    if isinstance(init, str) and init == "pathfinder" and logdensity_fn is None:
        raise ValueError("init='pathfinder' needs the log density.")
    if _is_svi_init(init) and (model_call is None or logdensity_fn is None):
        raise ValueError(f"init={init!r} needs the model and its log density.")
    if superchains is not None:
        size = num_chains // superchains
        if isinstance(init, str) and init == "pathfinder":
            points = pathfinder_positions(
                compiled, logdensity_fn, rng_key, superchains, superchains
            )
        elif _is_svi_init(init):
            points = svi_positions(
                model_call, init, compiled, logdensity_fn, rng_key, superchains
            )
        else:
            points = starting_positions(compiled, init, rng_key, superchains)
        return jax.tree.map(lambda x: jnp.repeat(x, size, axis=0), points)
    if isinstance(init, str) and init == "pathfinder":
        return pathfinder_positions(
            compiled,
            logdensity_fn,
            rng_key,
            num_chains,
            min(num_chains, PATHFINDER_MAX_PATHS),
        )
    if _is_svi_init(init):
        return svi_positions(
            model_call, init, compiled, logdensity_fn, rng_key, num_chains
        )
    if isinstance(init, str):
        if init == "uniform":
            leaves, treedef = jax.tree.flatten(compiled.prototype)
            keys = jax.random.split(rng_key, len(leaves))
            draws = [
                jax.random.uniform(
                    k, (num_chains,) + jnp.shape(x), jnp.result_type(x), -2.0, 2.0
                )
                for k, x in zip(keys, leaves, strict=True)
            ]
            return jax.tree.unflatten(treedef, draws)
        if init == "prior":
            return compiled.sample_prior(rng_key, num_chains)
        raise ValueError(
            "init must be 'uniform', 'prior', 'pathfinder', 'advi', a NumPyro "
            f"autoguide, a result or a dict; got {init!r}."
        )
    return jax.tree.map(lambda x: x[0], initial_particles(init, rng_key, 1, num_chains))


def sample_chains(
    rng_key: jax.Array,
    step_fn: Callable,
    states: Any,
    num_samples: int,
    thinning: int,
    progress=None,
) -> tuple[Any, tuple]:
    """Run all chains with a fixed kernel and keep every ``thinning``-th state.

    Returns the final states and a tuple of arrays with leading axes
    ``(num_chains, num_samples)``. The tuple holds the positions of the kept
    draws and, over the transitions behind each kept draw, the mean
    acceptance rate, a flag for any divergence and the total leapfrog steps.
    ``progress`` is a :class:`~numpyro_blackjax_samplers._progress.Progress`.
    """
    num_chains = jax.tree.leaves(states.position)[0].shape[0]

    def transition(states, key):
        states, info = jax.vmap(step_fn)(jax.random.split(key, num_chains), states)
        steps = getattr(info, "num_integration_steps", None)
        steps = jnp.ones(num_chains, jnp.int32) if steps is None else steps
        return states, (info.acceptance_rate, info.is_divergent, steps)

    def draw(states, xs):
        i, key = xs
        states, (accept, divergent, steps) = jax.lax.scan(
            transition, states, jax.random.split(key, thinning)
        )
        if progress is not None:
            progress.steps("sampling", i, num_samples, accept=accept.mean())
        return states, (states.position, accept.mean(0), divergent.any(0), steps.sum(0))

    states, (positions, accept, divergent, steps) = jax.lax.scan(
        draw, states, (jnp.arange(num_samples), jax.random.split(rng_key, num_samples))
    )

    def chains_first(x):
        return jnp.swapaxes(x, 0, 1)

    return states, (
        jax.tree.map(chains_first, positions),
        chains_first(accept),
        chains_first(divergent),
        chains_first(steps),
    )
