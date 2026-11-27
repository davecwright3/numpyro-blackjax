"""Turn a NumPyro model into the pieces a Blackjax sampler needs.

Everything here works in NumPyro's unconstrained space. Positions are dicts of
unconstrained values keyed by latent site name (a pytree), which is the
convention of both NumPyro and Blackjax; code that needs a flat vector calls
``jax.flatten_util.ravel_pytree`` at the point of use.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer.util import (
    compute_log_probs,
    constrain_fn,
    initialize_model,
    unconstrain_fn,
)

from numpyro_blackjax._compat import jacobian_site_name, unconstrain_reparam
from numpyro_blackjax.geometry import site_slices as ravel_layout

__all__ = ["CompiledModel", "compile_model", "compile_path"]

#: Draws per vectorised chunk in CompiledModel.constrain and .sample_prior.
CONSTRAIN_BATCH_SIZE = 4096

Position = dict[str, jax.Array]


class ModelCall(NamedTuple):
    """A model and the arguments a sampler's ``run`` passed to it."""

    model: Callable
    args: tuple
    kwargs: dict


class CompiledModel(NamedTuple):
    """A NumPyro model split into prior and likelihood in unconstrained space.

    Attributes
    ----------
    logprior_fn
        ``position -> scalar``. Log density of the prior in unconstrained
        space, including the log-abs-det-Jacobian of every support transform.
    loglikelihood_fn
        ``position -> scalar``. Log likelihood. Non-finite values (NaN, ±inf)
        are replaced by a large finite negative number, see ``compile_model``.
    sample_prior
        ``(rng_key, num_samples) -> position`` with leaves of shape
        ``(num_samples, ...)``. Exact prior draws in unconstrained space.
        Raises ``ValueError`` if the prior cannot be sampled directly.
    constrain
        Maps a batch of positions (leaves ``(num_samples, ...)``) to
        constrained values, including deterministic sites.
    prototype
        One valid position; fixes the pytree structure and leaf shapes.
    site_slices
        Where each latent site sits in ``ravel_pytree(position)`` order.
    dim
        Total number of unconstrained dimensions.
    prior_sites, likelihood_sites
        Names of the model sites assigned to each side (Jacobian sites are
        listed on the prior side under their ``_{name}_log_det`` names).
    logjoint_fn
        ``position -> scalar``. Unsanitised log joint density (prior plus
        likelihood) in unconstrained space, i.e. ``-potential_fn``.
    tempered_logdensity_fn
        ``(position, tempering_param) -> scalar``. Equal to
        ``logprior_fn(x) + tempering_param * loglikelihood_fn(x)``, but each
        underlying model is evaluated once. Samplers must use it for the
        tempered target: calling the two functions separately evaluates a
        reference path's reference model twice (XLA does not merge them).
    split_fn
        ``(position, sites) -> (prior, likelihood, site_prior)`` from one
        evaluation of the model. ``likelihood`` is not sanitised, and
        ``site_prior`` is the log prior, Jacobian terms included, of the named
        latent ``sites``. ``compile_path`` uses it to add one model's prior
        terms to the other's density without a second likelihood evaluation.
    complete_fn
        ``(rng_key, positions) -> positions``. Draws the latent sites missing
        from ``positions`` (leaves ``(num_samples, ...)``) from the prior given
        the sites present. Positions with every site are returned as given.
        Raises ``ValueError`` if a missing site cannot be sampled directly.
    """

    logprior_fn: Callable[[Position], jax.Array]
    loglikelihood_fn: Callable[[Position], jax.Array]
    sample_prior: Callable[[jax.Array, int], Position]
    constrain: Callable[[Position], dict[str, jax.Array]]
    prototype: Position
    site_slices: dict[str, slice]
    dim: int
    prior_sites: tuple[str, ...]
    likelihood_sites: tuple[str, ...]
    logjoint_fn: Callable[[Position], jax.Array]
    tempered_logdensity_fn: Callable[[Position, jax.Array], jax.Array]
    split_fn: Callable[[Position, tuple[str, ...]], tuple] | None = None
    complete_fn: Callable[[jax.Array, Position], Position] | None = None


def _base_distribution(fn: Any) -> Any:
    """Strip Independent / Expanded / Masked wrappers."""
    while hasattr(fn, "base_dist"):
        fn = fn.base_dist
    return fn


def _is_latent(site: dict) -> bool:
    return site["type"] == "sample" and not site["is_observed"]


def _role(site: dict, jacobian_sites: frozenset) -> str:
    """Which side of the tempering split a ``sample``-type site belongs to."""
    if site["name"] in jacobian_sites or not site["is_observed"]:
        return "prior"
    return "likelihood"


def compile_model(
    model: Callable,
    model_args: tuple = (),
    model_kwargs: dict | None = None,
    *,
    rng_key: jax.Array | None = None,
) -> CompiledModel:
    """Split a NumPyro model into prior and likelihood in unconstrained space.

    Site classification
    -------------------
    - **Prior:** latent (unobserved) ``sample`` sites, and the Jacobian terms of
      their support transforms. NumPyro records those Jacobians as *observed*
      factor sites named ``_{name}_log_det``; they are matched by name against
      the model's latent sites and always kept on the prior side.
    - **Likelihood:** observed ``sample`` sites and ``numpyro.factor`` sites,
      all of them. Write each prior term as a latent ``sample`` site.

    The split is only meaningful if the model's sample sites really are its
    prior. A model that samples one placeholder site and puts the true prior
    inside a ``numpyro.factor`` together with the likelihood will have its prior
    treated as likelihood; this cannot be detected here.

    Non-finite likelihoods
    ----------------------
    ``loglikelihood_fn`` replaces NaN and ±inf by a large finite negative
    number. Tempering multiplies the log likelihood by ``lambda`` in ``[0, 1]``,
    and ``0 * -inf`` is NaN. Gradients at such points may still be NaN;
    samplers must treat them as rejections.

    Parameters
    ----------
    model
        A NumPyro model with static structure and continuous latent sites.
    model_args, model_kwargs
        Arguments the model is called with (including observed data).
    rng_key
        Key used only to find one valid position (the ``prototype``).
    """
    model_kwargs = {} if model_kwargs is None else model_kwargs
    rng_key = jax.random.key(0) if rng_key is None else rng_key

    model_info = initialize_model(
        rng_key, model, model_args=model_args, model_kwargs=model_kwargs
    )
    model_trace = model_info.model_trace
    prototype = dict(model_info.param_info.z)

    latent_sites = {k: s for k, s in model_trace.items() if _is_latent(s)}
    if not latent_sites:
        raise ValueError("The model has no latent sample sites.")

    discrete = [k for k, s in latent_sites.items() if s["fn"].support.is_discrete]
    if discrete:
        raise ValueError(
            f"Discrete latent sites are not supported: {discrete}. "
            "Marginalise them out of the model first."
        )

    latent_names = tuple(latent_sites)
    jacobian_sites = frozenset(jacobian_site_name(k) for k in latent_names)
    clash = jacobian_sites & set(model_trace)
    if clash:
        raise ValueError(
            f"Model site names {sorted(clash)} collide with the names NumPyro "
            "uses for Jacobian terms; rename them."
        )

    # ---- densities -------------------------------------------------------

    def split_log_probs(
        position: Position, extra_sites: tuple[str, ...] = ()
    ) -> tuple[Any, Any, list, list, Any]:
        extra_names = frozenset(extra_sites) | {
            jacobian_site_name(k) for k in extra_sites
        }
        substituted = handlers.substitute(
            model, substitute_fn=partial(unconstrain_reparam, position)
        )
        log_probs, tr = compute_log_probs(substituted, model_args, model_kwargs, {})
        prior, likelihood, extra = 0.0, 0.0, 0.0
        prior_names, likelihood_names = [], []
        for name, log_prob in log_probs.items():
            if _role(tr[name], jacobian_sites) == "prior":
                prior = prior + log_prob
                prior_names.append(name)
                if name in extra_names:
                    extra = extra + log_prob
            else:
                likelihood = likelihood + log_prob
                likelihood_names.append(name)
        return prior, likelihood, prior_names, likelihood_names, extra

    def logprior_fn(position: Position) -> jax.Array:
        return jnp.asarray(split_log_probs(position)[0])

    def loglikelihood_fn(position: Position) -> jax.Array:
        return _sanitise(jnp.asarray(split_log_probs(position)[1]))

    def logjoint_fn(position: Position) -> jax.Array:
        prior, likelihood, *_ = split_log_probs(position)
        return jnp.asarray(prior + likelihood)

    def tempered_logdensity_fn(position: Position, tempering_param) -> jax.Array:
        prior, likelihood, *_ = split_log_probs(position)
        return jnp.asarray(prior) + tempering_param * _sanitise(jnp.asarray(likelihood))

    _, _, prior_sites, likelihood_sites, _ = split_log_probs(prototype)

    def split_fn(position: Position, sites: tuple[str, ...]) -> tuple:
        prior, likelihood, _, _, extra = split_log_probs(position, sites)
        return jnp.asarray(prior), jnp.asarray(likelihood), jnp.asarray(extra)

    # ---- prior draws -----------------------------------------------------

    not_samplable = []
    improper = set()
    for name, site in latent_sites.items():
        if isinstance(_base_distribution(site["fn"]), dist.ImproperUniform):
            not_samplable.append(f"'{name}' has an improper prior")
            improper.add(name)

    def sample_prior(rng_key: jax.Array, num_samples: int) -> Position:
        if not_samplable:
            raise ValueError(
                "The prior cannot be sampled directly: "
                + "; ".join(not_samplable)
                + ". Supply initial particles and a reference density instead."
            )
        keys = jax.random.split(rng_key, num_samples)
        return draw_prior_chunked(keys)

    def draw_prior_one(rng_key: jax.Array) -> Position:
        tr = handlers.trace(handlers.seed(model, rng_key)).get_trace(
            *model_args, **model_kwargs
        )
        params = {name: tr[name]["value"] for name in latent_names}
        return unconstrain_fn(model, model_args, model_kwargs, params)

    # Jitted and chunked, like constrain below. Drawing from the prior runs the
    # whole model, likelihood factors included; under jit XLA drops the unused
    # likelihood values, and lax.map bounds what is left by the chunk size.
    # (An eager vmap over every draw, as Predictive does, evaluates the
    # likelihood for all draws at once and runs out of memory.)
    draw_prior_chunked = jax.jit(
        lambda keys: jax.lax.map(draw_prior_one, keys, batch_size=CONSTRAIN_BATCH_SIZE)
    )

    # ---- sites missing from starting points ------------------------------

    def complete_one(rng_key: jax.Array, known: Position, missing: tuple) -> Position:
        substituted = handlers.substitute(
            model, substitute_fn=partial(unconstrain_reparam, known)
        )
        tr = handlers.trace(handlers.seed(substituted, rng_key)).get_trace(
            *model_args, **model_kwargs
        )
        params = {name: tr[name]["value"] for name in latent_names}
        full = unconstrain_fn(model, model_args, model_kwargs, params)
        return {name: full[name] for name in missing}

    def complete_fn(rng_key: jax.Array, positions: Position) -> Position:
        missing = tuple(n for n in latent_names if n not in positions)
        if not missing:
            return positions
        undrawable = [n for n in missing if n in improper]
        if undrawable:
            raise ValueError(
                f"The starting points lack the sites {undrawable}, which cannot "
                "be sampled directly (improper prior). Supply starting points "
                "with every site."
            )
        known = {n: positions[n] for n in latent_names if n in positions}
        num = jax.tree.leaves(known)[0].shape[0]
        keys = jax.random.split(rng_key, num)
        drawn = jax.jit(
            lambda keys, known: jax.lax.map(
                lambda args: complete_one(args[0], args[1], missing),
                (keys, known),
                batch_size=CONSTRAIN_BATCH_SIZE,
            )
        )(keys, known)
        return {**positions, **drawn}

    # ---- back to constrained space ---------------------------------------

    def constrain_one(position: Position) -> dict[str, jax.Array]:
        return constrain_fn(
            model, model_args, model_kwargs, position, return_deterministic=True
        )

    # Chunked: constraining runs the whole model, likelihood included, so one
    # vmap over every draw needs (draws x data) memory (61 GB for 4M draws of
    # a 2000-row logistic regression). lax.map bounds it by the chunk size.
    constrain_chunked = jax.jit(
        lambda positions: jax.lax.map(
            constrain_one, positions, batch_size=CONSTRAIN_BATCH_SIZE
        )
    )

    def constrain(positions: Position) -> dict[str, jax.Array]:
        return constrain_chunked(positions)

    site_slices = ravel_layout(prototype)

    return CompiledModel(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        tempered_logdensity_fn=tempered_logdensity_fn,
        sample_prior=sample_prior,
        constrain=constrain,
        prototype=prototype,
        site_slices=site_slices,
        dim=sum(s.stop - s.start for s in site_slices.values()),
        prior_sites=tuple(prior_sites),
        likelihood_sites=tuple(likelihood_sites),
        logjoint_fn=logjoint_fn,
        split_fn=split_fn,
        complete_fn=complete_fn,
    )


def sanitise_floor(dtype) -> jax.Array:
    """The finite value that replaces a non-finite log likelihood of ``dtype``."""
    return -1e-6 * jnp.finfo(dtype).max


def _sanitise(value: jax.Array) -> jax.Array:
    """Replace NaN and +-inf by a large finite negative number."""
    if not jnp.issubdtype(value.dtype, jnp.floating):
        value = value.astype(jnp.result_type(float))
    return jnp.where(jnp.isfinite(value), value, sanitise_floor(value.dtype))


def compile_path(
    model: Callable,
    reference: Callable,
    model_args: tuple = (),
    model_kwargs: dict | None = None,
    reference_args: tuple | None = None,
    reference_kwargs: dict | None = None,
    *,
    num_checks: int = 4,
    rng_key: jax.Array | None = None,
) -> CompiledModel:
    r"""A tempering path from the posterior of ``reference`` to that of ``model``.

    The targets are :math:`\pi_\lambda \propto p_{\text{ref}}^{1-\lambda}
    p^{\lambda}`, where :math:`p` and :math:`p_{\text{ref}}` are the two
    unnormalised posteriors (log joints). In the returned
    :class:`CompiledModel`, ``logprior_fn`` is the reference log joint and
    ``loglikelihood_fn`` is the difference of log joints, so a tempered SMC
    run started from reference posterior draws estimates
    :math:`\log(Z / Z_{\text{ref}})`, a log Bayes factor.

    Contract: a latent site in both models has the same shape and support
    (checked by comparing ``constrain`` at a few points), and the reference
    posterior is positive wherever the model's is. Where either log joint is
    not finite the difference is set to a large negative number, which
    confines the path to the reference's support.

    The models may have different latent sites. Each model's log joint is then
    extended with the log prior (and Jacobian) of the sites only the other
    model has, so the path runs over the union of the sites. A site in both
    models keeps each model's own prior. Prior terms are evaluated at the full
    position and may depend on any site. Each model is traced once per density
    evaluation. A prior written as a ``numpyro.factor`` counts as likelihood
    and is not carried over. ``constrain`` returns every site, shared sites
    and deterministic sites from ``model`` first, plus the reference's
    deterministic sites when the site sets differ.

    ``sample_prior`` of the result raises: start the run from draws of the
    reference posterior (e.g. a previous run's result).

    ``reference_args`` / ``reference_kwargs`` default to the model's.
    """
    model_kwargs = {} if model_kwargs is None else model_kwargs
    reference_args = model_args if reference_args is None else reference_args
    reference_kwargs = model_kwargs if reference_kwargs is None else reference_kwargs
    target = compile_model(model, model_args, model_kwargs, rng_key=rng_key)
    ref = compile_model(reference, reference_args, reference_kwargs, rng_key=rng_key)

    shared = tuple(k for k in target.prototype if k in ref.prototype)
    only_model = tuple(k for k in target.prototype if k not in ref.prototype)
    only_ref = tuple(k for k in ref.prototype if k not in target.prototype)
    union = bool(only_model or only_ref)

    def layout(m):
        return {k: jnp.shape(m.prototype[k]) for k in shared}

    if layout(target) != layout(ref):
        raise ValueError(
            "Where the model and the reference share a site name they must have "
            "the same latent sites with the same shapes; got "
            f"{layout(target)} and {layout(ref)}."
        )
    prototype = {**target.prototype, **{k: ref.prototype[k] for k in only_ref}}
    key = jax.random.key(1) if rng_key is None else rng_key
    points = jax.tree.map(
        lambda x: (
            x + jax.random.normal(key, (num_checks,) + jnp.shape(x), jnp.result_type(x))
        ),
        prototype,
    )

    def restrict(m, positions):
        return {k: positions[k] for k in m.prototype}

    a = target.constrain(restrict(target, points))
    b = ref.constrain(restrict(ref, points))
    mismatched = [
        k for k in shared if not np.allclose(a[k], b[k], rtol=1e-6, atol=1e-9)
    ]
    if mismatched:
        raise ValueError(
            f"Latent sites {mismatched} have different supports in the model and "
            "the reference."
        )

    def joints(position: Position) -> tuple[jax.Array, jax.Array]:
        """Reference log joint and sanitised difference, one evaluation each.

        With different site sets, each model's log joint also holds the prior
        of the sites only the other model has. That prior comes from the other
        model's own trace, so no likelihood is evaluated twice.
        """
        if union:
            prior, likelihood, extra_model = target.split_fn(position, only_model)
            ref_prior, ref_likelihood, extra_ref = ref.split_fn(position, only_ref)
            joint = prior + likelihood + extra_ref
            ref_joint = ref_prior + ref_likelihood + extra_model
        else:
            joint, ref_joint = target.logjoint_fn(position), ref.logjoint_fn(position)
        difference = jnp.where(
            jnp.isfinite(joint) & jnp.isfinite(ref_joint), joint - ref_joint, jnp.nan
        )
        return ref_joint, _sanitise(difference)

    def logprior_fn(position: Position) -> jax.Array:
        return joints(position)[0] if union else ref.logjoint_fn(position)

    def loglikelihood_fn(position: Position) -> jax.Array:
        return joints(position)[1]

    def tempered_logdensity_fn(position: Position, tempering_param) -> jax.Array:
        ref_joint, difference = joints(position)
        return ref_joint + tempering_param * difference

    def constrain(positions: Position) -> dict[str, jax.Array]:
        out = target.constrain(restrict(target, positions))
        if not union:
            return out
        return {**ref.constrain(restrict(ref, positions)), **out}

    def complete_fn(rng_key, positions):
        absent = [k for k in only_ref if k not in positions]
        if absent:
            raise ValueError(
                f"The starting points lack the reference's sites {absent}; they "
                "must come from the reference posterior."
            )
        return target.complete_fn(rng_key, positions)

    def sample_prior(rng_key, num_samples):
        raise ValueError(
            "A reference path starts from the reference posterior: pass init=... "
            "(e.g. the result of a run on the reference model)."
        )

    site_slices = ravel_layout(prototype)
    return target._replace(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        tempered_logdensity_fn=tempered_logdensity_fn,
        sample_prior=sample_prior,
        constrain=constrain,
        prototype=prototype,
        site_slices=site_slices,
        dim=sum(s.stop - s.start for s in site_slices.values()),
        complete_fn=complete_fn,
        prior_sites=(),
        likelihood_sites=(),
    )
