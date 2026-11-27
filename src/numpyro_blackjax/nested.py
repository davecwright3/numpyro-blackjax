"""Nested sampling for NumPyro models, with Blackjax's nested slice sampler."""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from numpyro_blackjax.model import compile_model

__all__ = ["NestedSampling", "NestedSamplingResult"]

NUM_VOLUME_SIMULATIONS = 100


@dataclasses.dataclass(frozen=True)
class NestedSamplingResult:
    """Output of :meth:`NestedSampling.run`.

    Attributes
    ----------
    positions
        The dead points followed by the final live points, in unconstrained
        space, keyed by site, with leaves ``(num_points, ...)``.
    log_weights
        Normalised log posterior weights of the points, averaged over
        simulated prior volumes.
    log_Z
        Log evidence, the mean over ``NUM_VOLUME_SIMULATIONS`` simulations of
        the prior volumes.
    log_Z_err
        Standard deviation of the log evidence over the same simulations. It
        measures the statistical error of one run. It leaves out the bias from
        inner chains that mix too little.
    loglikelihood
        Log likelihood of each point.
    num_live, num_delete, num_inner_steps
        The settings used.
    num_steps
        Nested sampling iterations. Each one replaces ``num_delete`` points.
    num_likelihood_evaluations
        Likelihood evaluations in the inner slice chains.
    reached_max_steps
        True if the run stopped at ``max_steps`` before the termination
        criterion.
    model, model_args, model_kwargs
        The model and the arguments ``run`` passed to it, for
        :meth:`to_arviz_adapter`.
    """

    positions: Any
    log_weights: jax.Array
    log_Z: jax.Array
    log_Z_err: jax.Array
    loglikelihood: jax.Array
    num_live: int
    num_delete: int
    num_inner_steps: int
    num_steps: int
    num_likelihood_evaluations: int
    reached_max_steps: bool
    _constrain: Callable = dataclasses.field(repr=False)
    model: Callable | None = dataclasses.field(default=None, repr=False)
    model_args: tuple = dataclasses.field(default=(), repr=False)
    model_kwargs: dict = dataclasses.field(default_factory=dict, repr=False)

    @property
    def num_points(self) -> int:
        return int(self.log_weights.shape[0])

    @property
    def ess(self) -> jax.Array:
        """Effective sample size of the weighted points (Kish)."""
        return jnp.exp(-logsumexp(2 * self.log_weights))

    def get_weighted_samples(self) -> tuple[dict[str, jax.Array], jax.Array]:
        """All points, constrained, with their normalised log weights."""
        return self._constrain(self.positions), self.log_weights

    def resampled_positions(
        self, num_samples: int | None = None, rng_key: jax.Array | None = None
    ) -> Any:
        """Equally weighted unconstrained positions, drawn with replacement by weight.

        The default number of draws is the effective sample size, rounded.
        """
        num_samples = max(int(self.ess), 1) if num_samples is None else num_samples
        rng_key = jax.random.key(0) if rng_key is None else rng_key
        idx = jax.random.choice(
            rng_key, self.num_points, (num_samples,), p=jnp.exp(self.log_weights)
        )
        return jax.tree.map(lambda x: x[idx], self.positions)

    def get_samples(
        self,
        rng_key: jax.Array | None = None,
        num_samples: int | None = None,
        *,
        group_by_chain: bool = False,
    ) -> dict[str, jax.Array]:
        """Equally weighted posterior samples in constrained space.

        The points are resampled with replacement by weight, so repeated draws
        are exact copies. The default number of draws is the effective sample
        size. Use :meth:`get_weighted_samples` for estimators that accept
        weights. ``group_by_chain=True`` adds a leading chain axis of length 1,
        as NumPyro's jaxns ``NestedSampler.get_samples`` does.
        """
        samples = self._constrain(self.resampled_positions(num_samples, rng_key))
        if group_by_chain:
            samples = jax.tree.map(lambda x: x[None], samples)
        return samples

    def to_arviz_adapter(
        self, rng_key: jax.Array | None = None, num_samples: int | None = None
    ):
        """An adapter for ``arviz.from_numpyro``, with one chain.

        The draws are ``get_samples(rng_key, num_samples, group_by_chain=True)``,
        resampled once when the adapter is built. Use it as
        ``arviz.from_numpyro(result.to_arviz_adapter(), ...)``.
        """
        from numpyro_blackjax._arviz import ResultAdapter

        samples = self.get_samples(rng_key, num_samples, group_by_chain=True)
        return ResultAdapter(self, samples, ["chain", "draw"])

    def print_summary(self) -> None:
        """Print the evidence, the run's size and weighted posterior moments."""
        samples, log_w = self.get_weighted_samples()
        w = np.exp(np.asarray(log_w))
        print(
            f"log Z = {float(self.log_Z):.3f} +- {float(self.log_Z_err):.3f}; "
            f"{self.num_steps} steps, {self.num_points} points, "
            f"ESS {float(self.ess):.0f}, "
            f"{self.num_likelihood_evaluations:.3g} likelihood evaluations"
        )
        print(f"{'':>20} {'mean':>10} {'sd':>10}")
        for name, value in samples.items():
            x = np.asarray(value).reshape(self.num_points, -1)
            mean = w @ x
            sd = np.sqrt(np.maximum(w @ (x - mean) ** 2, 0.0))
            for j in range(x.shape[1]):
                label = name if x.shape[1] == 1 else f"{name}[{j}]"
                print(f"{label:>20} {mean[j]:10.4f} {sd[j]:10.4f}")


class NestedSampling:
    """Nested sampling (Skilling 2006) of a NumPyro model.

    The class uses Blackjax's nested slice sampler, :func:`blackjax.nss` (Yallup,
    Kroupa & Handley 2026, arXiv:2601.23252). Live points start as prior draws in
    unconstrained space. Each step deletes the ``num_delete`` lowest-likelihood
    points. A slice chain from a surviving point replaces each deleted point,
    constrained to likelihoods above the deleted level. The chains move along
    directions drawn from the covariance of the live points, and the chains of
    one step run vectorised. The run returns the log evidence and weighted
    posterior points.

    The prior and the likelihood are split as for
    :class:`~numpyro_blackjax.TemperedSMC`. Latent ``sample`` sites
    are the prior. Observed sites and factor sites are the likelihood. Every
    prior must be proper.

    Each step costs ``num_delete * num_inner_steps`` slice steps of a few
    likelihood evaluations each. A run takes about ``num_live * H / num_delete``
    steps for an information gain of ``H`` nats from prior to posterior. The
    default ``num_inner_steps`` grows with the dimension, so the cost grows at
    least with the square of the dimension.

    ``log_Z_err`` can be smaller than the scatter of ``log_Z`` between runs,
    for example when the posterior has modes of different widths.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites and proper priors.
    num_live
        Number of live points.
    num_delete
        Points deleted and replaced per step, run as parallel chains. Default
        ``num_live // 10``, at least 1. It must be at least 1 and below
        ``num_live``, or the constructor raises ``ValueError``. Deleting half
        the live points per step gave mode weights 2 to 3 times further off on
        10-D two-mode targets.
    num_inner_steps
        Slice steps per new point. Default ``5 * dim``, at least 10. Fewer
        steps leave the new point correlated with its start, which biases the
        evidence upward. Blackjax gives this warning for ``dim > 10``.
    dlogZ
        Stop when the live points could raise the log evidence by less than
        this, ``log(Z_dead + Z_live) - log(Z_dead) < dlogZ``. The result then
        includes the final live points with their prior volume. It must be
        positive, or the constructor raises ``ValueError``.
    max_steps
        Upper bound on the number of steps. A run that stops there warns and
        sets ``reached_max_steps`` in the result.
    progress_bar
        Show a tqdm bar with the step count, the evidence and ``dlogZ``.
    """

    def __init__(
        self,
        model: Callable,
        *,
        num_live: int = 1000,
        num_delete: int | None = None,
        num_inner_steps: int | None = None,
        dlogZ: float = 0.01,
        max_steps: int = 100_000,
        progress_bar: bool = False,
    ):
        num_delete = max(num_live // 10, 1) if num_delete is None else num_delete
        if not 1 <= num_delete < num_live:
            raise ValueError("num_delete must be at least 1 and below num_live.")
        if not dlogZ > 0:
            raise ValueError("dlogZ must be positive.")
        self.model = model
        self.num_live = num_live
        self.num_delete = num_delete
        self.num_inner_steps = num_inner_steps
        self.dlogZ = dlogZ
        self.max_steps = max_steps
        self.progress_bar = progress_bar

    def run(
        self, rng_key: jax.Array, *model_args, **model_kwargs
    ) -> NestedSamplingResult:
        """Run the sampler, passing ``model_args`` and ``model_kwargs`` to the model."""
        import blackjax
        from blackjax.ns.utils import finalise, log_weights

        compiled = compile_model(
            self.model,
            model_args,
            model_kwargs,
        )
        num_inner_steps = (
            max(10, 5 * compiled.dim)
            if self.num_inner_steps is None
            else self.num_inner_steps
        )
        algorithm = blackjax.nss(
            compiled.logprior_fn,
            compiled.loglikelihood_fn,
            num_inner_steps,
            num_delete=self.num_delete,
        )
        prior_key, init_key, run_key, weight_key = jax.random.split(rng_key, 4)
        live = jax.jit(algorithm.init)(
            compiled.sample_prior(prior_key, self.num_live), init_key
        )
        step = jax.jit(algorithm.step)
        log_dlogZ_stop = math.log(math.expm1(self.dlogZ))

        bar = None
        if self.progress_bar:
            from tqdm.auto import tqdm

            bar = tqdm(desc="NestedSampling", unit="step")
        dead, evaluations, num_steps = [], [], 0
        try:
            while num_steps < self.max_steps:
                live, info = step(jax.random.fold_in(run_key, num_steps), live)
                dead.append(info)
                evaluations.append(info.update_info)
                num_steps += 1
                gap = float(live.integrator.logZ_live - live.integrator.logZ)
                if bar is not None:
                    bar.update(1)
                    bar.set_postfix(
                        logZ=f"{float(live.integrator.logZ):.4g}",
                        dlogZ=f"{float(jnp.logaddexp(0.0, gap)):.3g}",
                    )
                if gap < log_dlogZ_stop:
                    break
        finally:
            if bar is not None:
                bar.close()
        reached_max_steps = num_steps >= self.max_steps
        if reached_max_steps:
            warnings.warn(
                f"NestedSampling stopped at max_steps={self.max_steps} before reaching "
                f"dlogZ={self.dlogZ}. The final live points are included, but the "
                "evidence and weights are less accurate.",
                stacklevel=2,
            )

        final = finalise(live, dead, update_info=False)
        log_w = log_weights(weight_key, final, shape=NUM_VOLUME_SIMULATIONS)
        log_Z_draws = logsumexp(log_w, axis=0)
        mean_log_w = jnp.mean(log_w, axis=-1)
        info = jax.tree.map(lambda *xs: jnp.concatenate(xs), *evaluations)
        # int64 on the host: the int32 sum overflows past about 2e9 evaluations.
        num_evaluations = int(
            np.sum(np.asarray(info.num_expansions, dtype=np.int64))
            + np.sum(np.asarray(info.num_shrink, dtype=np.int64))
            + info.num_shrink.size
        )
        return NestedSamplingResult(
            positions=final.particles.position,
            log_weights=mean_log_w - logsumexp(mean_log_w),
            log_Z=jnp.mean(log_Z_draws),
            log_Z_err=jnp.std(log_Z_draws),
            loglikelihood=final.particles.loglikelihood,
            num_live=self.num_live,
            num_delete=self.num_delete,
            num_inner_steps=num_inner_steps,
            num_steps=num_steps,
            num_likelihood_evaluations=num_evaluations,
            reached_max_steps=reached_max_steps,
            _constrain=compiled.constrain,
            model=self.model,
            model_args=model_args,
            model_kwargs=model_kwargs,
        )
