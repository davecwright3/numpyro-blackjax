"""Rounds of thermodynamic integration on refined ladders (Malnati et al. Sec. 3.4)."""

from __future__ import annotations

from typing import Any

import jax

from numpyro_blackjax.ti.ladders import neyman_ladder

__all__ = ["run_rounds"]


def run_rounds(
    sampler,
    rng_key: jax.Array,
    *model_args,
    rounds: tuple[int, ...] = (10000, 100000),
    init: Any = None,
    neyman_kwargs: dict | None = None,
    **model_kwargs,
) -> list:
    """Tune once, then run on ladders refined round by round.

    Round 1 runs on the sampler's own ``ladder`` as given (a rung count is
    linear here: ``adapt`` does not apply). Each later round runs on
    ``neyman_ladder(previous_result, n, **neyman_kwargs)`` for ``n`` in
    ``rounds``, with the same :class:`~numpyro_blackjax.results.Tuning` and the
    sampler's other settings. Rounds are not combined: the last result is the
    answer, and the earlier ones only shape its ladder.

    Parameters
    ----------
    sampler
        A :class:`~numpyro_blackjax.ThermodynamicIntegration`.
    rng_key
        Split by ``jax.random.split(rng_key, len(rounds) + 2)``: the first key
        tunes, the others run the rounds in order.
    *model_args, **model_kwargs
        Passed to the model.
    rounds
        Number of rungs of each round after the first. May be empty.
    init
        Passed to :meth:`~numpyro_blackjax.ThermodynamicIntegration.tune`.
    neyman_kwargs
        Keyword arguments of :func:`~numpyro_blackjax.neyman_ladder`, such as
        ``method`` or ``floor``.

    Returns
    -------
    list of TIResult
        One per round, in order: ``len(rounds) + 1`` results.
    """
    neyman_kwargs = {} if neyman_kwargs is None else neyman_kwargs
    keys = jax.random.split(rng_key, len(rounds) + 2)
    tuning = sampler.tune(keys[0], *model_args, init=init, **model_kwargs)
    first = sampler._with_ladder(sampler.betas)  # one sweep, no adaptation
    results = [first.run(keys[1], *model_args, tuning=tuning, **model_kwargs)]
    for key, num_rungs in zip(keys[2:], rounds, strict=True):
        ladder = neyman_ladder(results[-1], num_rungs, **neyman_kwargs)
        results.append(
            sampler._with_ladder(ladder).run(
                key, *model_args, tuning=tuning, **model_kwargs
            )
        )
    return results
