"""Thermodynamic integration with forward and backward sweeps (Malnati et al.)."""

from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from numpyro_blackjax.geometry import ravel_particles
from numpyro_blackjax.mcmc._chees_warmup import (
    healthy_start,
    settle_chains,
    within_chain_chees_warmup,
)
from numpyro_blackjax.mcmc._run import outlier_chains, starting_positions
from numpyro_blackjax.mcmc.chees import STIFF_RATIO, ChEES
from numpyro_blackjax.model import ModelCall, compile_model, compile_path
from numpyro_blackjax.results import TIResult, Tuning
from numpyro_blackjax.ti.chunks import finish, start
from numpyro_blackjax.ti.ladders import check_ladder, ladder_linear, neyman_ladder
from numpyro_blackjax.ti.sweep import SweepState, advance

__all__ = ["ThermodynamicIntegration"]


# The pilots are ChEES warmups with ChEES's defaults, read from its signature
# so that they stay one source of truth.
_CHEES = {
    name: p.default
    for name, p in inspect.signature(ChEES.__init__).parameters.items()
    if p.default is not inspect.Parameter.empty
}


def pilot_start(logdensity, step_sizes, inverse_mass_matrices):
    """Where a pilot's second warmup phase starts, as ChEES starts it.

    Chains that :func:`~numpyro_blackjax.mcmc._run.outlier_chains` flags (log
    density far below the others', or not finite) are left out. Returns the
    median step size and mean diagonal inverse mass matrix of the other
    chains, and the number flagged.
    """
    flagged = outlier_chains(logdensity, _CHEES["outlier_threshold"])
    step, imm = healthy_start(step_sizes, inverse_mass_matrices, flagged)
    return step, imm, flagged.sum()


class ThermodynamicIntegration:
    r"""Thermodynamic integration on a dense ladder (Malnati et al. 2026).

    Estimates :math:`\log Z` of a NumPyro model (prior to posterior) or, with a
    ``reference`` model, the log Bayes factor :math:`\log(Z / Z_{\text{ref}})`
    (reference posterior to the model's posterior, along
    :func:`~numpyro_blackjax.model.compile_path`). The integrand
    :math:`\Delta(x)` is the log likelihood, or the difference of the two log
    joints on a model switch, and the target at :math:`\beta` is
    ``tempered_logdensity_fn(x, beta)`` with :math:`\beta` traced, so the model
    compiles once per run.

    The method (Malnati, Kralj & Olum, arXiv 2610.24354):

    1. **Pilots** (:meth:`tune`). ChEES warmups, with ChEES's defaults, at a
       few fixed :math:`\beta` values from 0 to 1, each with
       ``num_chains // 2`` chains. They run in order, each from the previous
       one's final states; the first starts from ``init``. Each pilot tunes a
       step size, a diagonal inverse mass matrix and a trajectory length.
    2. **Sweep** (:meth:`run`). Half the chains go up the ladder from the
       :math:`\beta=0` pilot's states and half go down from the
       :math:`\beta=1` pilot's, one HMC transition per rung. Between pilots,
       each chain's step size and trajectory length are interpolated linearly
       in :math:`\beta` on a log scale, and its inverse mass matrix as a
       precision, linear in :math:`\beta`. All chains take the same, jittered
       number of leapfrog steps: the larger direction's trajectory length over
       step size. Moving to a new :math:`\beta` recomputes the log density and
       gradient; with the settings frozen, each transition leaves
       :math:`\pi_\beta` invariant. :math:`\Delta` is recorded after each transition.
    3. **Estimates.** ``ti``: the mean of the upward and downward per-chain
       trapezoid integrals of :math:`\Delta`, reported as ``log_Z``. ``ais``:
       annealed importance sampling from the upward chains' log weights. ``bar``:
       Bennett's acceptance ratio on both directions' log weights. ``gap``:
       downward minus upward TI. A gap many errors wide means the chains lag
       behind :math:`\beta` ("thermic lag"); use more rungs.

    Two setups give a ``ti`` error (``result.ti_error_method`` names it):

    - Many chains (at least 16, 8 per direction; on a GPU 256 or more) and
      about :math:`10^4` rungs: ``"chains"``, half the root sum of the two
      directions' variances of the mean of the per-chain integrals. With m
      chains per direction it rests on m - 1 degrees of freedom per
      direction, so it is itself uncertain for small m.
    - One chain per direction (``num_chains=2``), on a CPU, and about
      :math:`10^5` rungs: ``"groups"``, the paper's error (Sec. 5.1-5.2)
      from the spread of :math:`\Delta` in 10 groups of consecutive rungs
      along the sweep (:func:`~numpyro_blackjax.ti.estimators.groups_error`).
      On the paper's toy model and a 20-D Gaussian it was calibrated or
      slightly conservative from 4000 to :math:`10^5` rungs.

    Neither error includes lag bias; check ``gap`` for that.

    By default, a ladder given as a number of rungs ``n`` is adaptive
    (Malnati et al. Sec. 3.4): :meth:`run` sweeps a linear ladder of
    ``first_rungs`` rungs, places ``n`` rungs with
    :func:`~numpyro_blackjax.neyman_ladder` (density proportional to the
    spread of :math:`\Delta`), and sweeps those with the same tuning. On a
    20-D Gaussian (64 chains, 16 seeds), a 250-rung first round and a
    1000-rung second round gave a gap of 1.7 against 5.3 for 1000 linear
    rungs and a TI spread over seeds of 0.18 against 0.28; the TI bias was
    consistent with zero in both (-0.04 +- 0.04 and -0.01 +- 0.07)
    (benchmarks/results/2026-12-11_ti-neyman-rerun). Pass
    ``adapt=False`` for one sweep on the linear ladder, or pass an array
    ladder, which is always used as given.

    Parameters
    ----------
    model
        A NumPyro model with continuous latent sites.
    reference
        A NumPyro model to integrate *from*: the run estimates
        ``log(Z_model / Z_reference)``. Their latent sites may differ: the
        path runs over the union of the sites (see
        :func:`~numpyro_blackjax.model.compile_path`). Without ``init``, the
        first pilot starts from the reference's prior; see :meth:`tune`.
    num_chains
        All chains, even and at least 2: half go up and half go down. One per
        direction is the paper's setup, with the ``ti`` error from groups of
        rungs; with more, the error comes from the spread over chains and at
        least 16 are recommended.
    ladder
        A number of rungs, or any 1-D array of at least 2 :math:`\beta`
        values that starts at exactly 0, ends at exactly 1, and is strictly
        increasing. :func:`ladder_linear`, :func:`ladder_power`, and
        :func:`ladder_sigmoid` build common ladders. Any other array raises
        ``ValueError``. A number of rungs is placed adaptively unless
        ``adapt=False``; an array is swept as given.
    adapt
        With an integer ``ladder``, run a linear first round and return a
        second round on a Neyman ladder of ``ladder`` rungs (default True).
        With ``adapt=False``, ``run`` is one sweep on ``ladder_linear(ladder)``.
        Ignored for an array ladder. :meth:`run_rounds` and the chunk API
        always sweep the sampler's ladder as given.
    first_rungs
        Rungs of the linear first round (default 250, at least 2), clipped to
        the number of rungs in ``ladder``.
    reference_args, reference_kwargs
        Arguments for the reference model; they default to the model's.
    store_trace
        Keep :math:`\Delta` and the acceptance of every chain at every rung in
        ``result.trace``.
    chain_batch_size
        Advance this many chains at a time, in sequence, to bound memory. None
        (default) advances all at once.
    pilot_betas
        Number of evenly spaced pilots (default 5, at least 2), or an array of
        pilot :math:`\beta` values from 0 to 1.
    pilot_num_warmup
        Warmup transitions per pilot; ChEES's default ``num_warmup`` (1000).
        The best length is still to be measured.
    jitter_amount
        Fraction of the leapfrog count that is jittered, in pilots and sweep.
    max_leapfrog_steps
        Upper bound on leapfrog steps per transition.

    Raises
    ------
    ValueError
        For a ``num_chains``, ``ladder``, ``first_rungs`` or ``pilot_betas``
        outside those described.
    """

    def __init__(
        self,
        model: Callable,
        reference: Callable | None = None,
        *,
        num_chains: int,
        ladder: Any,
        reference_args: tuple | None = None,
        reference_kwargs: dict | None = None,
        store_trace: bool = False,
        adapt: bool = True,
        first_rungs: int = 250,
        chain_batch_size: int | None = None,
        pilot_betas: Any = 5,
        pilot_num_warmup: int = _CHEES["num_warmup"],
        jitter_amount: float = _CHEES["jitter_amount"],
        max_leapfrog_steps: int = _CHEES["max_leapfrog_steps"],
    ):
        if int(num_chains) != num_chains or num_chains < 2 or num_chains % 2:
            raise ValueError(
                "num_chains must be even and at least 2 (half go up the ladder, "
                f"half go down); got {num_chains!r}."
            )
        self.betas = check_ladder(ladder)
        if np.ndim(pilot_betas) == 0:
            if int(pilot_betas) != pilot_betas or pilot_betas < 2:
                raise ValueError(f"pilot_betas must be >= 2; got {pilot_betas!r}.")
            self.pilot_betas = jnp.linspace(0.0, 1.0, int(pilot_betas))
        else:
            self.pilot_betas = check_ladder(pilot_betas)
        if int(first_rungs) != first_rungs or first_rungs < 2:
            raise ValueError(
                f"first_rungs must be an integer >= 2; got {first_rungs!r}."
            )
        self.adapt = bool(adapt) and np.ndim(ladder) == 0
        self.first_rungs = int(first_rungs)
        self.model = model
        self.reference = reference
        self.reference_args = reference_args
        self.reference_kwargs = reference_kwargs
        self.num_chains = int(num_chains)
        self.store_trace = store_trace
        self.chain_batch_size = chain_batch_size
        self.pilot_num_warmup = pilot_num_warmup
        self.jitter_amount = jitter_amount
        self.max_leapfrog_steps = max_leapfrog_steps

    def _compile(self, model_args, model_kwargs):
        if self.reference is None:
            return compile_model(self.model, model_args, model_kwargs)
        return compile_path(
            self.model,
            self.reference,
            model_args,
            model_kwargs,
            self.reference_args,
            self.reference_kwargs,
        )

    def _with_ladder(self, ladder) -> ThermodynamicIntegration:
        """A copy of this sampler on another ladder, with the same settings."""
        other = copy.copy(self)
        other.betas = check_ladder(ladder)
        other.adapt = False
        return other

    def _pilot(self, compiled):
        """A jitted ChEES warmup at a traced beta, as ChEES runs it."""
        _, unravel = ravel_pytree(compiled.prototype)
        num_chains = self.num_chains // 2
        first = int(_CHEES["first_phase_fraction"] * self.pilot_num_warmup)
        second = self.pilot_num_warmup - first
        cap = min(_CHEES["first_phase_max_leapfrog_steps"], self.max_leapfrog_steps)

        @jax.jit
        def pilot(key, positions, beta):
            def logdensity(x):
                return compiled.tempered_logdensity_fn(unravel(x), beta)

            first_key, second_key = jax.random.split(key)
            step, imm, states = _CHEES["initial_step_size"], None, None
            gradients = jnp.zeros((), positions.dtype)
            num_flagged = jnp.zeros((), jnp.int32)
            if first > 0:
                settled = settle_chains(
                    logdensity,
                    positions,
                    first_key,
                    first,
                    _CHEES["first_phase_max_extensions"],
                    cap,
                    _CHEES["initial_step_size"],
                    _CHEES["outlier_threshold"],
                    STIFF_RATIO,
                )
                step, imm, num_flagged = pilot_start(
                    settled.states.logdensity,
                    settled.step_sizes,
                    settled.inverse_mass_matrices,
                )
                states, positions = settled.states, settled.states.position
                gradients = gradients + jnp.sum(settled.gradients)
            warmup = within_chain_chees_warmup(
                logdensity,
                num_chains,
                jitter_amount=self.jitter_amount,
                target_acceptance_rate=_CHEES["target_acceptance_rate"],
                decay_rate=_CHEES["decay_rate"],
                max_leapfrog_steps=self.max_leapfrog_steps,
                initial_inverse_mass_matrix=imm,
            )
            (states, parameters), trace = warmup.run(
                second_key,
                positions,
                step,
                optax.adam(_CHEES["learning_rate"]),
                second,
                initial_states=states,
            )
            step = parameters["step_size"]
            (num_leapfrog,) = parameters["integration_steps_params"]
            gradients = gradients + jnp.sum(trace.info.num_integration_steps)
            return (
                states.position,
                step,
                parameters["inverse_mass_matrix"],
                num_leapfrog * step,
                gradients,
                num_flagged,
            )

        return pilot

    def tune(
        self, rng_key: jax.Array, *model_args, init=None, **model_kwargs
    ) -> Tuning:
        """Run the pilot warmups; return a :class:`~numpyro_blackjax.results.Tuning`.

        ``init`` is where the first pilot's chains start: any ``init`` that
        :class:`~numpyro_blackjax.ChEES` takes. It defaults to ``"prior"``:
        prior draws for a model alone and, with a ``reference``, draws from
        the reference's prior, from which the first pilot (at
        :math:`\beta = 0`, the reference posterior) adapts. Draws from the
        reference posterior also work and spare that pilot the trip from the
        prior. Sites only the model has, which such draws lack, are drawn from
        the model's prior given the other sites. Draws that include every site
        are used as given. Raises ``ValueError`` if a site to be drawn from a
        prior has an improper prior.
        """
        compiled = self._compile(model_args, model_kwargs)
        if init is None:
            init = "prior"
        init_key, pilot_key = jax.random.split(rng_key)
        if self.reference is not None and isinstance(init, str) and init == "prior":
            # The path's own prior cannot be sampled (compile_path refuses, for
            # TemperedSMC's sake). Here the first pilot adapts at beta = 0, the
            # reference posterior, so it can start from the reference's prior.
            ref_args, ref_kwargs = self.reference_args, self.reference_kwargs
            reference = compile_model(
                self.reference,
                model_args if ref_args is None else ref_args,
                model_kwargs if ref_kwargs is None else ref_kwargs,
            )
            positions = reference.sample_prior(init_key, self.num_chains // 2)
        else:
            positions = starting_positions(
                compiled,
                init,
                init_key,
                self.num_chains // 2,
                model_call=ModelCall(self.model, model_args, model_kwargs),
            )
        # Sites only the model has (starting points from the reference lack
        # them) are drawn from the model's prior given the others.
        positions = compiled.complete_fn(jax.random.fold_in(init_key, 1), positions)
        positions = ravel_particles(positions)
        pilot = self._pilot(compiled)
        out = []
        for p, beta in enumerate(self.pilot_betas):
            result = pilot(jax.random.fold_in(pilot_key, p), positions, beta)
            positions = result[0]
            out.append(result)
        final, step, imm, length, gradients, flagged = zip(*out, strict=True)
        flagged = [int(f) for f in flagged]
        if any(flagged):
            warnings.warn(
                "ThermodynamicIntegration: after the first warmup phase of the pilots "
                f"at beta = {np.asarray(self.pilot_betas).tolist()}, {flagged} of "
                f"{self.num_chains // 2} chains had log density far below the others "
                f"(threshold {_CHEES['outlier_threshold']} robust sds). They were left "
                "out of the starting step size and metric but not moved, so they may "
                "be stuck; check result.gap and the starting points (init).",
                stacklevel=2,
            )
        return Tuning(
            betas=self.pilot_betas,
            step_size=jnp.stack(step),
            inverse_mass_matrix=jnp.stack(imm),
            trajectory_length=jnp.stack(length),
            positions_beta0=final[0],
            positions_beta1=final[-1],
            num_gradients=sum(gradients),
        )

    def sweep_fn(self, *model_args, **model_kwargs) -> Callable:
        """Compile the model and return ``step(state, num_steps) -> SweepState``.

        ``step`` advances a sweep from :meth:`init_sweep` by up
        to ``num_steps`` steps and stops at the last rung. It is jitted once:
        ``num_steps`` is traced, so chunks of any size reuse one program, and
        splitting a sweep into chunks gives the result of one ``run``, bit for
        bit. ``step`` holds the model arguments; keep it for the whole sweep.
        After a resume (a pickled state in a new process), make a new one with
        the same arguments.
        """
        compiled = self._compile(model_args, model_kwargs)
        advance_jit = jax.jit(
            functools.partial(
                advance,
                compiled,
                jitter_amount=self.jitter_amount,
                max_leapfrog_steps=self.max_leapfrog_steps,
                chain_batch_size=self.chain_batch_size,
            )
        )

        def step(state, num_steps):
            if state.position.shape[1] != compiled.dim:
                raise ValueError(
                    f"The state has positions of dimension {state.position.shape[1]}; "
                    f"the model has {compiled.dim}."
                )
            return advance_jit(state, jnp.asarray(num_steps, jnp.int32))

        step.compiled = compiled
        return step

    def run(
        self,
        rng_key: jax.Array,
        *model_args,
        tuning: Tuning | None = None,
        init=None,
        **model_kwargs,
    ) -> TIResult:
        """Tune (unless ``tuning`` is given), sweep, and estimate.

        With adaptation (an integer ladder and ``adapt=True``), the sweep is
        two rounds: linear with ``first_rungs`` rungs, then
        ``neyman_ladder(first, n)``. The result is the second round's, with
        the first in ``result.first_round``; ``num_gradients`` counts the
        tuning and both sweeps. ``jax.random.split(rng_key, 3)`` gives the
        keys of the tuning, the first round and the second round. Without
        adaptation, the tuning key is the same and the sweep uses ``rng_key``.

        ``init`` is passed to :meth:`tune`; it is unused with ``tuning``.
        The same key gives the same result, with or without a ``tuning`` that
        :meth:`tune` made from the first of ``jax.random.split(rng_key, 3)``.

        Raises ``ValueError`` if :math:`\\Delta` was not finite at any rung,
        naming the rungs: any estimate would then be meaningless. Warns
        (``RuntimeWarning``) if the mean acceptance of either direction fell
        below 0.1 at any rung, with the :math:`\\beta` range of those rungs.
        """
        tune_key, first_key, second_key = jax.random.split(rng_key, 3)
        if tuning is None:
            tuning = self.tune(tune_key, *model_args, init=init, **model_kwargs)
        if not self.adapt:
            return self._sweep(rng_key, tuning, model_args, model_kwargs)
        n = self.betas.shape[0]
        first, second = self._rounds(
            (first_key, second_key),
            tuning,
            ladder_linear(min(self.first_rungs, n)),
            (n,),
            {},
            model_args,
            model_kwargs,
        )
        sweeps = (first.num_gradients - tuning.num_gradients) + (
            second.num_gradients - tuning.num_gradients
        )
        return dataclasses.replace(
            second, first_round=first, num_gradients=tuning.num_gradients + sweeps
        )

    def run_rounds(
        self,
        rng_key: jax.Array,
        *model_args,
        rounds: tuple[int, ...] = (10000, 100000),
        init: Any = None,
        neyman_kwargs: dict | None = None,
        **model_kwargs,
    ) -> list[TIResult]:
        """Tune once, then run on ladders refined round by round.

        Round 1 runs on the sampler's own ``ladder`` as given (a rung count is
        linear here: ``adapt`` does not apply). Each later round runs on
        ``neyman_ladder(previous_result, n, **neyman_kwargs)`` for ``n`` in
        ``rounds``, with the same :class:`~numpyro_blackjax.results.Tuning` and
        the sampler's other settings. Rounds are not combined: the last result is
        the answer, and the earlier ones only shape its ladder.

        Parameters
        ----------
        rng_key
            Split by ``jax.random.split(rng_key, len(rounds) + 2)``: the first key
            tunes, the others run the rounds in order.
        *model_args, **model_kwargs
            Passed to the model.
        rounds
            Number of rungs of each round after the first. May be empty.
        init
            Passed to :meth:`tune`.
        neyman_kwargs
            Keyword arguments of :func:`~numpyro_blackjax.neyman_ladder`, such as
            ``floor``.

        Returns
        -------
        list of TIResult
            One per round, in order: ``len(rounds) + 1`` results.
        """
        keys = jax.random.split(rng_key, len(rounds) + 2)
        tuning = self.tune(keys[0], *model_args, init=init, **model_kwargs)
        return self._rounds(
            keys[1:],
            tuning,
            self.betas,
            rounds,
            {} if neyman_kwargs is None else neyman_kwargs,
            model_args,
            model_kwargs,
        )

    def init_sweep(
        self, rng_key: jax.Array, *model_args, tuning: Tuning, **model_kwargs
    ) -> SweepState:
        """The state before the first step of a sweep run in chunks.

        The keys come from ``rng_key`` as in :meth:`run`, so the finished sweep
        equals ``run(rng_key, ..., tuning=tuning)`` with ``adapt=False``. The model
        is compiled to check ``tuning``; raises ``ValueError`` if it was made for
        another number of chains or another model.
        """
        compiled = self._compile(model_args, model_kwargs)
        return self._start(rng_key, tuning, compiled.dim)

    def finish_sweep(self, state: SweepState, *model_args, **model_kwargs) -> TIResult:
        """Record the last draws and compute the estimates of a finished sweep.

        Compiles the model once more, for its last evaluation of :math:`\\Delta`
        and to map the final positions back to sites. Raises ``ValueError`` if the
        sweep has steps left, or if :math:`\\Delta` was not finite at any rung
        (naming the rungs).
        """
        compiled = self._compile(model_args, model_kwargs)
        return finish(state, compiled, ModelCall(self.model, model_args, model_kwargs))

    def _start(self, rng_key, tuning, dim) -> SweepState:
        return start(
            self.betas, self.num_chains, self.store_trace, rng_key, tuning, dim
        )

    def _sweep(self, rng_key, tuning, model_args, model_kwargs) -> TIResult:
        """One sweep on ``self.betas``, as the chunk API runs it."""
        step = self.sweep_fn(*model_args, **model_kwargs)
        state = step(
            self._start(rng_key, tuning, step.compiled.dim), self.betas.shape[0]
        )
        model_call = ModelCall(self.model, model_args, model_kwargs)
        return finish(state, step.compiled, model_call, tuning=tuning)

    def _rounds(
        self,
        keys,
        tuning,
        first_ladder,
        rounds,
        neyman_kwargs,
        model_args,
        model_kwargs,
    ) -> list[TIResult]:
        """Sweep ``first_ladder``, then a Neyman ladder of each size in ``rounds``
        placed from the previous result; one key per sweep, one tuning for all."""
        results = [
            self._with_ladder(first_ladder)._sweep(
                keys[0], tuning, model_args, model_kwargs
            )
        ]
        for key, num_rungs in zip(keys[1:], rounds, strict=True):
            ladder = neyman_ladder(results[-1], num_rungs, **neyman_kwargs)
            results.append(
                self._with_ladder(ladder)._sweep(key, tuning, model_args, model_kwargs)
            )
        return results
