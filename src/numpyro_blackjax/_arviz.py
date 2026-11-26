"""Adapters that let ``arviz.from_numpyro`` read this package's results."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import numpy as np
from arviz_base.io_numpyro import NumPyroInferenceAdapter

if TYPE_CHECKING:
    from numpyro_blackjax.nested import NestedSamplingResult
    from numpyro_blackjax.results import MCMCResult, TemperedSMCResult


class _ResultAdapter(NumPyroInferenceAdapter):
    """Shared setup: the model and its arguments come from the result."""

    def __init__(self, result, sample_shape: tuple[int, ...]):
        if result.model is None:
            raise ValueError("The result does not hold the model it was run on.")
        super().__init__(
            result,
            model=result.model,
            model_args=result.model_args,
            model_kwargs=result.model_kwargs,
            sample_shape=sample_shape,
        )


class MCMCResultAdapter(_ResultAdapter):
    """An :class:`~numpyro_blackjax.MCMCResult` as ``arviz.from_numpyro`` reads it.

    ArviZ calls ``get_samples()`` without arguments and expects draws grouped
    by chain, so this adapter groups them.
    """

    def __init__(self, result: MCMCResult):
        super().__init__(result, (result.num_chains, result.num_samples))

    @property
    def sample_dims(self) -> list[str]:
        return ["chain", "draw"]

    def get_samples(self, seed=None, **kwargs):
        return self.posterior.get_samples(group_by_chain=True)

    def get_sample_stats(self, **kwargs) -> dict[str, np.ndarray]:
        # ArviZ's names; never "num_steps", which ArviZ turns into a NUTS tree depth
        result = self.posterior
        stats = {
            "acceptance_rate": result.acceptance_rate,
            "diverging": result.is_divergent,
            "n_steps": result.num_integration_steps,
            **result.extra_fields,
        }
        return {k: np.asarray(jax.device_get(v)) for k, v in stats.items()}


class TemperedSMCResultAdapter(_ResultAdapter):
    """Pooled or single-run SMC particles, with one ``sample`` dim."""

    def __init__(self, result: TemperedSMCResult, run: int | None):
        stopped = np.asarray(result.reached_max_steps)
        selected = np.flatnonzero(stopped if run is None else stopped[[run]])
        if selected.size:
            runs = list(selected) if run is None else [run]
            raise ValueError(
                f"Run(s) {runs} stopped at max_steps before reaching lambda = 1, so "
                "their particles are not posterior draws. Pass run= to export a run "
                "that finished, or rerun with a larger max_steps."
            )
        self._samples = result.get_samples(run)
        num = jax.tree.leaves(self._samples)[0].shape[0]
        super().__init__(result, (num,))

    @property
    def sample_dims(self) -> list[str]:
        return ["sample"]

    def get_samples(self, seed=None, **kwargs):
        return self._samples


class NestedSamplingResultAdapter(_ResultAdapter):
    """Resampled nested sampling points, as one chain."""

    def __init__(self, result: NestedSamplingResult, rng_key, num_samples):
        # resampled once, so every group ArviZ builds sees the same draws
        self._samples = result.get_samples(rng_key, num_samples, group_by_chain=True)
        num = jax.tree.leaves(self._samples)[0].shape[1]
        super().__init__(result, (1, num))

    @property
    def sample_dims(self) -> list[str]:
        return ["chain", "draw"]

    def get_samples(self, seed=None, **kwargs):
        return self._samples
