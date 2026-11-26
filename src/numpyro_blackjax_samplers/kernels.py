"""Mutation kernels for SMC: an MCMC kernel together with its tuning rule.

A :class:`Mutation` moves a population of equally weighted particles under a
target log density. It returns its tuning parameters, and the SMC step passes
them to the next mutation. It does not depend on tempering or on NumPyro.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.special import logsumexp

from numpyro_blackjax_samplers.geometry import (
    all_finite,
    bind_metric_estimator,
    ravel_particles,
    resolve_metric_estimator,
)
from numpyro_blackjax_samplers.gmm import fit_gmm, gmm_logpdf, gmm_sample, scale_gmm

__all__ = [
    "GlobalMove",
    "HMCParams",
    "IndependenceProposal",
    "Mutation",
    "MutationInfo",
    "gmm_move",
    "hmc_mutation",
    "map_particles",
    "resolve_global_move",
]


class Mutation(NamedTuple):
    """An MCMC move over a particle population plus its tuning state.

    init
        ``(particles, logdensity_fn, batch_size) -> params``. Initial tuning
        state, computed from the starting population and its target.
    apply
        ``(rng_key, particles, logdensity_fn, params, batch_size) ->
        (particles, params, MutationInfo)``. The particles must be equally
        weighted draws from (approximately) ``logdensity_fn``.
    """

    init: Callable
    apply: Callable


class MutationInfo(NamedTuple):
    """Diagnostics of one mutation, each of shape ``(num_mcmc_steps,)``."""

    acceptance_rate: jax.Array  # mean over particles
    acceptance_rate_p10: jax.Array  # 10th percentile over particles
    step_size: jax.Array
    num_integration_steps: jax.Array
    num_divergent: jax.Array
    global_acceptance_rate: jax.Array  # NaN without a global move


class HMCParams(NamedTuple):
    inverse_mass_matrix: Any
    log_step_size: jax.Array


def map_particles(fn: Callable, batch_size: int) -> Callable:
    """Map ``fn`` over the leading particle axis.

    With ``batch_size > 0`` the particles go through in sequential batches of
    ``batch_size``, to bound peak memory. Otherwise ``fn`` is ``vmap``-ed.
    """
    if batch_size > 0:
        return lambda *args: jax.lax.map(lambda a: fn(*a), args, batch_size=batch_size)
    return jax.vmap(fn)


class IndependenceProposal(NamedTuple):
    """A user-supplied proposal for the global move, fixed during a run.

    Both functions work on one particle's values of the move's sites, in
    unconstrained space, as a dict keyed by site with the sites' shapes.

    sample
        ``rng_key -> dict``. One draw.
    log_prob
        ``dict -> scalar``. The normalised log density of ``sample``. The
        density must be positive wherever the target is, unless the fitted
        mixture covers the rest.
    """

    sample: Callable[[jax.Array], dict]
    log_prob: Callable[[dict], jax.Array]


class GlobalMove(NamedTuple):
    """Configuration of the independence Metropolis-Hastings move.

    Build one with :func:`gmm_move`.
    """

    sites: tuple[str, ...] | None
    num_components: int
    num_em_iterations: int
    covariance: str
    covariance_scale: float
    weight_floor: float
    proposal: IndependenceProposal | None = None
    proposal_weight: float = 0.0


def gmm_move(
    sites: tuple[str, ...] | list[str] | None = None,
    *,
    num_components: int = 4,
    num_em_iterations: int = 20,
    covariance: str = "full",
    covariance_scale: float = 1.0,
    weight_floor: float = 0.1,
    proposal: IndependenceProposal | None = None,
    proposal_weight: float = 0.5,
) -> GlobalMove:
    r"""An independence Metropolis-Hastings move on a subset of sites.

    At the start of each mutation a Gaussian mixture :math:`q` is fitted by EM
    to the particles' values of ``sites`` (all latent sites if ``None``), in
    unconstrained space. Before every HMC sweep each particle proposes new
    values :math:`y \sim q` for those sites, keeping the others, and accepts
    with probability
    :math:`\min\{1, \pi(x')\,q(x_S) / (\pi(x)\,q(y))\}`, where :math:`x_S` is
    the current value of the sites and :math:`x'` is :math:`x` with :math:`x_S`
    replaced by :math:`y`. The proposal does not depend on the current
    position. It is the only move in the sampler that can take particles
    between well-separated modes, and so correct mode weights that resampling
    got wrong.

    With ``cross_fit=True`` in :func:`hmc_mutation`, a mixture fitted on one
    half of the population moves the other half, so a particle's proposal does
    not depend on that particle.

    Parameters
    ----------
    sites
        Names of the latent sites the move updates, or ``None`` for all of
        them. Choose the few multimodal sites, because a full-covariance mixture
        estimated from the particles is poor in many dimensions.
    num_components
        Mixture components. More components than modes is harmless.
    num_em_iterations
        EM iterations per fit. A fit costs ``O(num_em_iterations * K * N *
        m^2)`` per mutation, for ``K`` components, ``N`` particles and
        ``m`` dimensions. The cost matters only for a cheap likelihood.
    covariance
        ``"full"`` or ``"diag"`` component covariances.
    covariance_scale
        Multiplies the component standard deviations of the proposal.
    weight_floor
        The proposal's component weights are
        ``(1 - weight_floor) * fitted + weight_floor / num_components``. Every
        component therefore has weight at least ``weight_floor /
        num_components``, and a mode with few particles is still proposed.
        Must be in ``[0, 1]``.
    proposal
        An :class:`IndependenceProposal` over ``sites`` that does not come
        from the particles, for example one built from a search of the data.
        The move then proposes from the mixture
        :math:`(1 - w)\,q_\text{fitted} + w\,q_\text{user}`, with
        :math:`w` = ``proposal_weight``. The fitted mixture proposes only
        where particles already are. A user proposal can put particles in a
        mode that none has reached. The move stays exact for any proposal. A
        poor proposal is rejected, at a cost of one log-density evaluation per
        particle and sweep.
    proposal_weight
        :math:`w` above, in ``(0, 1]``. With 1 the mixture is not fitted.
        Ignored without ``proposal``.

    Raises
    ------
    ValueError
        If ``weight_floor`` or ``proposal_weight`` is out of range.
    """
    if not 0.0 <= weight_floor <= 1.0:
        raise ValueError("weight_floor must be in [0, 1].")
    if proposal is not None and not 0.0 < proposal_weight <= 1.0:
        raise ValueError("proposal_weight must be in (0, 1].")
    return GlobalMove(
        None if sites is None else tuple(sites),
        num_components,
        num_em_iterations,
        covariance,
        covariance_scale,
        weight_floor,
        proposal,
        float(proposal_weight) if proposal is not None else 0.0,
    )


AUTO_GLOBAL_MOVE_MAX_DIM = 32


def resolve_global_move(global_move, dim: int) -> GlobalMove | None:
    """Resolve ``global_move`` for a model with ``dim`` unconstrained dimensions.

    ``"auto"`` becomes ``gmm_move()`` over all sites if
    ``dim <= AUTO_GLOBAL_MOVE_MAX_DIM``, and no global move otherwise.
    ``None`` and :class:`GlobalMove` instances are returned unchanged. Any other
    string raises ``ValueError``.
    """
    if isinstance(global_move, str):
        if global_move != "auto":
            raise ValueError("global_move must be 'auto', None or a gmm_move(...).")
        return gmm_move() if dim <= AUTO_GLOBAL_MOVE_MAX_DIM else None
    return global_move


def _halves(tree):
    half = jax.tree.leaves(tree)[0].shape[0] // 2
    return (
        jax.tree.map(lambda x: x[:half], tree),
        jax.tree.map(lambda x: x[half:], tree),
    )


# Cross-fitting: an estimate fitted on half k of the particles moves the other
# half. _per_half fits; _cross_apply moves.


def _per_half(fit, data, extra, cross_fit: bool):
    """``fit(data, extra)``, or with ``cross_fit`` the pair of fits to the halves.

    With ``cross_fit``, ``extra`` is a pair: entry k goes with half k.
    """
    if not cross_fit:
        return fit(data, extra)
    first, second = _halves(data)
    return fit(first, extra[0]), fit(second, extra[1])


def _cross_apply(move, estimate, args, batch_size: int, cross_fit: bool):
    """Map ``move(estimate, *one particle's args)`` over the particles.

    With ``cross_fit``, ``estimate`` is a pair from :func:`_per_half`, and each
    half moves with the estimate fitted on the other half.
    """
    if not cross_fit:
        return map_particles(partial(move, estimate), batch_size)(*args)
    first, second = _halves(args)
    moved = [
        map_particles(partial(move, e), batch_size)(*group)
        for group, e in ((first, estimate[1]), (second, estimate[0]))
    ]
    return jax.tree.map(lambda a, b: jnp.concatenate([a, b]), *moved)


def hmc_mutation(
    metric: str | Callable = "fisher_diag",
    *,
    num_mcmc_steps: int = 5,
    target_acceptance_rate: float = 0.8,
    trajectory_length: float = math.pi / 2,
    max_num_integration_steps: int = 64,
    step_size_jitter: float = 0.2,
    adaptation_rate: float = 1.0,
    initial_step_size: float | None = None,
    cross_fit: bool = True,
    global_move: str | GlobalMove | None = "auto",
) -> Mutation:
    r"""Fixed-length HMC, retuned from the particle population at every SMC step.

    All tuning parameters are shared across particles. At the start of each
    mutation the metric is re-estimated from the particles and the gradients of
    the current target at them. If the new estimate is not finite, the previous
    one is kept. After each sweep the step size is updated by
    :math:`\log\epsilon \mathrel{+}= \text{rate}\,(\bar a - a^*)`, where
    :math:`\bar a` is the mean acceptance rate over particles. The step size is
    in metric-normalised units, so it carries over between temperatures. Each
    trajectory has ``ceil(trajectory_length / step_size)`` leapfrog steps,
    clipped to ``[1, max_num_integration_steps]``.

    Parameters
    ----------
    metric
        Name of a metric estimator in
        :data:`~numpyro_blackjax_samplers.geometry.METRIC_ESTIMATORS`, or a
        callable ``(positions, grads) -> inverse_mass_matrix`` such as
        :func:`~numpyro_blackjax_samplers.geometry.block`. See
        :mod:`~numpyro_blackjax_samplers.geometry`.
    num_mcmc_steps
        HMC sweeps per mutation.
    target_acceptance_rate
        Mean acceptance rate :math:`a^*` that the step size adaptation aims for.
    trajectory_length
        Integration time in metric-normalised units, where a well-preconditioned
        target has unit scale. Trajectories keep this length as the step size
        shrinks, until ``max_num_integration_steps`` caps them.
    max_num_integration_steps
        Upper bound on the leapfrog steps per trajectory.
    step_size_jitter
        Each particle's step size is multiplied by a uniform draw from
        ``[1 - step_size_jitter, 1 + step_size_jitter]``, to avoid resonances.
    adaptation_rate
        The rate in the step size update above.
    initial_step_size
        Step size of the first mutation. Defaults to ``dim ** -0.25``.
    cross_fit
        Split the population in two and move each half with the metric
        estimated from the other half. A metric estimated from the particles it
        then moves makes each particle's kernel depend on that particle, which
        biases the evidence estimate low. The bias grows with the number of
        metric parameters and with the step size. With a ``dense`` metric and
        1000 particles on a 30-D Gaussian it was about -0.16 in log Z without
        cross-fitting, and within two standard errors of zero with it. Diagonal
        metrics showed no measurable bias. The step size is still adapted from
        the whole population.
    global_move
        ``"auto"`` (default), ``None``, or a :func:`gmm_move`. With a global
        move, an independence Metropolis-Hastings step with a Gaussian-mixture
        proposal fitted to the particles precedes each HMC sweep. It moves
        particles between modes and so corrects mode weights, which HMC and
        resampling cannot do. ``"auto"`` uses ``gmm_move()`` over all sites
        when the particles have at most ``AUTO_GLOBAL_MOVE_MAX_DIM`` (32)
        dimensions, and no global move above that. The threshold was not
        measured: the move was benchmarked on 2-D and 10-D targets only. For a
        larger model, pass ``gmm_move(sites=[...])`` with the few multimodal
        sites.

    Raises
    ------
    ValueError
        If ``global_move`` is a string other than ``"auto"``.

    Returns
    -------
    Mutation
    """
    resolve_global_move(global_move, 0)  # validate early
    estimator = resolve_metric_estimator(metric)
    kernel = blackjax.hmc.build_kernel()

    def estimate_one(states, previous):
        bound = bind_metric_estimator(
            estimator, jax.tree.map(lambda x: x[0], states.position)
        )
        estimate = bound(
            ravel_particles(states.position), ravel_particles(states.logdensity_grad)
        )
        if previous is None:
            return estimate
        ok = all_finite(estimate)
        return jax.tree.map(
            lambda new, old: jnp.where(ok, new, old), estimate, previous
        )

    def estimate_metric(states, previous):
        """Return one metric, or a pair with ``cross_fit``."""
        if previous is None and cross_fit:
            previous = (None, None)
        return _per_half(estimate_one, states, previous, cross_fit)

    def selected(move, position):
        if move is None or move.sites is None:
            return position
        return {k: position[k] for k in move.sites}

    def fit_proposal(move: GlobalMove, rng_key, positions):
        x = ravel_particles(selected(move, positions))
        gmm = fit_gmm(
            rng_key,
            x,
            move.num_components,
            num_iterations=move.num_em_iterations,
            covariance=move.covariance,
        )
        floor = move.weight_floor
        log_weights = jnp.log(
            (1.0 - floor) * jnp.exp(gmm.log_weights) + floor / move.num_components
        )
        return scale_gmm(gmm._replace(log_weights=log_weights), move.covariance_scale)

    def fit_proposals(move: GlobalMove, rng_key, positions):
        if move.proposal_weight == 1.0:  # the user proposal alone
            return (None, None) if cross_fit else None
        keys = jax.random.split(rng_key) if cross_fit else rng_key
        return _per_half(
            lambda x, key: fit_proposal(move, key, x), positions, keys, cross_fit
        )

    def global_step(move: GlobalMove, logdensity_fn, gmm, key, state):
        sample_key, user_key, choice_key, accept_key = jax.random.split(key, 4)
        current, unravel = ravel_pytree(selected(move, state.position))
        user = move.proposal
        w = move.proposal_weight

        def user_draw():
            draw = ravel_pytree(user.sample(user_key))[0]
            if draw.shape != current.shape:
                raise ValueError(
                    f"proposal.sample returned {draw.shape[0]} values for sites with "
                    f"{current.shape[0]}; it must return a dict over the move's sites."
                )
            return draw.astype(current.dtype)

        def log_q(x):
            terms = []
            if w < 1.0:
                terms.append(jnp.log1p(-w) + gmm_logpdf(gmm, x))
            if w > 0.0:
                terms.append(math.log(w) + user.log_prob(unravel(x)).astype(x.dtype))
            return logsumexp(jnp.stack(terms))

        if w == 0.0:
            proposal = gmm_sample(sample_key, gmm).astype(current.dtype)
        elif w == 1.0:
            proposal = user_draw()
        else:
            use_user = jax.random.uniform(choice_key) < w
            proposal = jnp.where(
                use_user, user_draw(), gmm_sample(sample_key, gmm).astype(current.dtype)
            )
        position = dict(state.position) | unravel(proposal)
        new = blackjax.hmc.init(position, logdensity_fn)
        log_ratio = new.logdensity - state.logdensity + log_q(current) - log_q(proposal)
        log_u = jnp.log(jax.random.uniform(accept_key, dtype=log_ratio.dtype))
        accept = jnp.isfinite(log_ratio) & (log_u < log_ratio)
        state = jax.tree.map(lambda a, b: jnp.where(accept, a, b), new, state)
        return state, accept.astype(log_ratio.dtype)

    def init_states(particles, logdensity_fn, batch_size):
        return map_particles(lambda x: blackjax.hmc.init(x, logdensity_fn), batch_size)(
            particles
        )

    def init(particles, logdensity_fn, batch_size: int = 0) -> HMCParams:
        states = init_states(particles, logdensity_fn, batch_size)
        flat = ravel_particles(particles)
        dim = flat.shape[1]
        step_size = dim**-0.25 if initial_step_size is None else initial_step_size
        return HMCParams(
            inverse_mass_matrix=estimate_metric(states, None),
            log_step_size=jnp.asarray(math.log(step_size), flat.dtype),
        )

    def apply(
        rng_key, particles, logdensity_fn, params: HMCParams, batch_size: int = 0
    ):
        states = init_states(particles, logdensity_fn, batch_size)
        inverse_mass_matrix = estimate_metric(states, params.inverse_mass_matrix)
        num_particles = states.logdensity.shape[0]
        dtype = states.logdensity.dtype
        rng_key, fit_key = jax.random.split(rng_key)
        dim = sum(math.prod(x.shape[1:]) for x in jax.tree.leaves(particles))
        move = resolve_global_move(global_move, dim)
        proposals = None if move is None else fit_proposals(move, fit_key, particles)

        def global_sweep(key, states):
            keys = jax.random.split(key, num_particles)
            return _cross_apply(
                lambda gmm, *a: global_step(move, logdensity_fn, gmm, *a),
                proposals,
                (keys, states),
                batch_size,
                cross_fit,
            )

        def sweep(carry, key):
            states, log_step_size = carry
            step_size = jnp.exp(log_step_size)
            num_integration_steps = jnp.clip(
                jnp.ceil(trajectory_length / step_size), 1, max_num_integration_steps
            ).astype(jnp.int32)

            jitter_key, kernel_key, global_key = jax.random.split(key, 3)
            if move is None:
                global_acceptance = jnp.asarray(jnp.nan, dtype)
            else:
                states, accepted = global_sweep(global_key, states)
                global_acceptance = jnp.mean(accepted)
            jitter = jax.random.uniform(
                jitter_key,
                (num_particles,),
                dtype,
                1.0 - step_size_jitter,
                1.0 + step_size_jitter,
            )

            def one(metric, key, state, factor):
                state, info = kernel(
                    key,
                    state,
                    logdensity_fn,
                    step_size * factor,
                    metric,
                    num_integration_steps,
                )
                return state, info.acceptance_rate, info.is_divergent

            keys = jax.random.split(kernel_key, num_particles)
            states, acceptance, divergent = _cross_apply(
                one, inverse_mass_matrix, (keys, states, jitter), batch_size, cross_fit
            )
            acceptance = jnp.where(jnp.isfinite(acceptance), acceptance, 0.0)
            mean_acceptance = jnp.mean(acceptance)
            log_step_size = log_step_size + adaptation_rate * (
                mean_acceptance - target_acceptance_rate
            )
            info = MutationInfo(
                acceptance_rate=mean_acceptance,
                acceptance_rate_p10=jnp.quantile(acceptance, 0.1),
                step_size=step_size,
                num_integration_steps=num_integration_steps,
                num_divergent=jnp.sum(divergent),
                global_acceptance_rate=global_acceptance,
            )
            return (states, log_step_size), info

        (states, log_step_size), info = jax.lax.scan(
            sweep,
            (states, params.log_step_size),
            jax.random.split(rng_key, num_mcmc_steps),
        )
        return states.position, HMCParams(inverse_mass_matrix, log_step_size), info

    return Mutation(init, apply)
