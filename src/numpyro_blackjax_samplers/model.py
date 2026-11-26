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

from numpyro_blackjax_samplers._compat import jacobian_site_name, unconstrain_reparam

__all__ = ["CompiledModel", "compile_model", "compile_path"]

#: Draws per vectorised chunk in CompiledModel.constrain and .sample_prior.
CONSTRAIN_BATCH_SIZE = 4096

Position = dict[str, jax.Array]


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


def _base_distribution(fn: Any) -> Any:
    """Strip Independent / Expanded / Masked wrappers."""
    while hasattr(fn, "base_dist"):
        fn = fn.base_dist
    return fn


def _is_latent(site: dict) -> bool:
    return site["type"] == "sample" and not site["is_observed"]


def _role(site: dict, jacobian_sites: frozenset, prior_factor_sites: frozenset) -> str:
    """Which side of the tempering split a ``sample``-type site belongs to."""
    name = site["name"]
    if name in jacobian_sites or not site["is_observed"]:
        return "prior"
    if name in prior_factor_sites or site["infer"].get("smc_role") == "prior":
        return "prior"
    return "likelihood"


def compile_model(
    model: Callable,
    model_args: tuple = (),
    model_kwargs: dict | None = None,
    *,
    prior_factor_sites: tuple[str, ...] = (),
    rng_key: jax.Array | None = None,
) -> CompiledModel:
    """Split a NumPyro model into prior and likelihood in unconstrained space.

    Site classification
    -------------------
    - **Prior:** latent (unobserved) ``sample`` sites, and the Jacobian terms of
      their support transforms. NumPyro records those Jacobians as *observed*
      factor sites named ``_{name}_log_det``; they are matched by name against
      the model's latent sites and always kept on the prior side.
    - **Likelihood:** observed ``sample`` sites and ``numpyro.factor`` sites.
    - **Override:** an observed site goes to the prior side if its name is in
      ``prior_factor_sites`` or it was created with
      ``infer={"smc_role": "prior"}``. Such a prior cannot be sampled directly,
      so ``sample_prior`` raises for these models.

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
    prior_factor_sites
        Names of observed/factor sites to assign to the prior side.
    rng_key
        Key used only to find one valid position (the ``prototype``).
    """
    model_kwargs = {} if model_kwargs is None else model_kwargs
    rng_key = jax.random.key(0) if rng_key is None else rng_key
    prior_factor_sites_ = frozenset(prior_factor_sites)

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

    unknown = prior_factor_sites_ - {
        k for k, s in model_trace.items() if s["type"] == "sample" and s["is_observed"]
    }
    if unknown:
        raise ValueError(
            f"prior_factor_sites {sorted(unknown)} are not observed or factor "
            "sites of the model."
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

    def split_log_probs(position: Position) -> tuple[Any, Any, list, list]:
        substituted = handlers.substitute(
            model, substitute_fn=partial(unconstrain_reparam, position)
        )
        log_probs, tr = compute_log_probs(substituted, model_args, model_kwargs, {})
        prior, likelihood = 0.0, 0.0
        prior_names, likelihood_names = [], []
        for name, log_prob in log_probs.items():
            if _role(tr[name], jacobian_sites, prior_factor_sites_) == "prior":
                prior = prior + log_prob
                prior_names.append(name)
            else:
                likelihood = likelihood + log_prob
                likelihood_names.append(name)
        return prior, likelihood, prior_names, likelihood_names

    def logprior_fn(position: Position) -> jax.Array:
        return jnp.asarray(split_log_probs(position)[0])

    def loglikelihood_fn(position: Position) -> jax.Array:
        return _sanitise(jnp.asarray(split_log_probs(position)[1]))

    def logjoint_fn(position: Position) -> jax.Array:
        prior, likelihood, _, _ = split_log_probs(position)
        return jnp.asarray(prior + likelihood)

    def tempered_logdensity_fn(position: Position, tempering_param) -> jax.Array:
        prior, likelihood, _, _ = split_log_probs(position)
        return jnp.asarray(prior) + tempering_param * _sanitise(jnp.asarray(likelihood))

    _, _, prior_sites, likelihood_sites = split_log_probs(prototype)

    # ---- prior draws -----------------------------------------------------

    not_samplable = []
    for name, site in latent_sites.items():
        if isinstance(_base_distribution(site["fn"]), dist.ImproperUniform):
            not_samplable.append(f"'{name}' has an improper prior")
    for name in prior_sites:
        if name not in jacobian_sites and name not in latent_sites:
            not_samplable.append(f"'{name}' is a factor assigned to the prior")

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

    # ---- back to constrained space ---------------------------------------

    def constrain_one(position: Position) -> dict[str, jax.Array]:
        return constrain_fn(
            model, model_args, model_kwargs, position, return_deterministic=True
        )

    # Chunked: constraining runs the whole model, likelihood included, so one
    # vmap over every draw needs (draws x data) memory (61 GB for 4M draws of
    # a 2000-row logistic regression). lax.map bounds it by the chunk size.
    constrain_chunked = jax.jit(
        lambda positions: jax.lax.map(constrain_one, positions, batch_size=CONSTRAIN_BATCH_SIZE)
    )

    def constrain(positions: Position) -> dict[str, jax.Array]:
        return constrain_chunked(positions)

    # ---- layout in ravel order (dict pytrees flatten in sorted-key order) -

    site_slices, offset = {}, 0
    for name in sorted(prototype):
        size = int(np.prod(jnp.shape(prototype[name]), dtype=int))
        site_slices[name] = slice(offset, offset + size)
        offset += size

    return CompiledModel(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        tempered_logdensity_fn=tempered_logdensity_fn,
        sample_prior=sample_prior,
        constrain=constrain,
        prototype=prototype,
        site_slices=site_slices,
        dim=offset,
        prior_sites=tuple(prior_sites),
        likelihood_sites=tuple(likelihood_sites),
        logjoint_fn=logjoint_fn,
    )


def _sanitise(value: jax.Array) -> jax.Array:
    """Replace NaN and +-inf by a large finite negative number."""
    if not jnp.issubdtype(value.dtype, jnp.floating):
        value = value.astype(jnp.result_type(float))
    floor = -1e-6 * jnp.finfo(value.dtype).max
    return jnp.where(jnp.isfinite(value), value, floor)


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

    Contract: both models have the same latent sites, with the same shapes and
    supports (checked by comparing ``constrain`` at a few points), and the
    reference posterior is positive wherever the model's is. Where either log
    joint is not finite the difference is set to a large negative number,
    which confines the path to the reference's support. A site that only one
    model uses can be added to the other with its prior and no likelihood
    term.

    ``sample_prior`` of the result raises: start the run from draws of the
    reference posterior (e.g. a previous run's result).

    ``reference_args`` / ``reference_kwargs`` default to the model's.
    """
    model_kwargs = {} if model_kwargs is None else model_kwargs
    reference_args = model_args if reference_args is None else reference_args
    reference_kwargs = model_kwargs if reference_kwargs is None else reference_kwargs
    target = compile_model(model, model_args, model_kwargs, rng_key=rng_key)
    ref = compile_model(reference, reference_args, reference_kwargs, rng_key=rng_key)

    def layout(m):
        return {k: jnp.shape(v) for k, v in m.prototype.items()}

    if layout(target) != layout(ref):
        raise ValueError(
            "The model and the reference must have the same latent sites with "
            f"the same shapes; got {layout(target)} and {layout(ref)}."
        )
    key = jax.random.key(1) if rng_key is None else rng_key
    points = jax.tree.map(
        lambda x: x + jax.random.normal(key, (num_checks,) + jnp.shape(x), jnp.result_type(x)),
        target.prototype,
    )
    a, b = target.constrain(points), ref.constrain(points)
    mismatched = [
        k for k in target.prototype if not np.allclose(a[k], b[k], rtol=1e-6, atol=1e-9)
    ]
    if mismatched:
        raise ValueError(
            f"Latent sites {mismatched} have different supports in the model and "
            "the reference."
        )

    def joints(position: Position) -> tuple[jax.Array, jax.Array]:
        """Reference log joint and sanitised difference, one evaluation each."""
        joint, ref_joint = target.logjoint_fn(position), ref.logjoint_fn(position)
        difference = jnp.where(
            jnp.isfinite(joint) & jnp.isfinite(ref_joint), joint - ref_joint, jnp.nan
        )
        return ref_joint, _sanitise(difference)

    def loglikelihood_fn(position: Position) -> jax.Array:
        return joints(position)[1]

    def tempered_logdensity_fn(position: Position, tempering_param) -> jax.Array:
        ref_joint, difference = joints(position)
        return ref_joint + tempering_param * difference

    def sample_prior(rng_key, num_samples):
        raise ValueError(
            "A reference path starts from the reference posterior: pass init=... "
            "(e.g. the result of a run on the reference model)."
        )

    return target._replace(
        logprior_fn=ref.logjoint_fn,
        loglikelihood_fn=loglikelihood_fn,
        tempered_logdensity_fn=tempered_logdensity_fn,
        sample_prior=sample_prior,
        prior_sites=(),
        likelihood_sites=(),
    )