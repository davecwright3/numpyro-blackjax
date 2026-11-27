"""The adapter that lets ``arviz.from_numpyro`` read this package's results."""

from __future__ import annotations

import jax
import numpy as np
from arviz_base.io_numpyro import NumPyroInferenceAdapter


class ResultAdapter(NumPyroInferenceAdapter):
    """A result's draws and sample stats, as ``arviz.from_numpyro`` reads them.

    The draws are fixed when the adapter is built, so every group ArviZ builds
    sees the same ones. Their leading axes match ``sample_dims``.
    """

    def __init__(self, result, samples, sample_dims, sample_stats=None):
        if result.model is None:
            raise ValueError("The result does not hold the model it was run on.")
        leaf = jax.tree.leaves(samples)[0]
        super().__init__(
            result,
            model=result.model,
            model_args=result.model_args,
            model_kwargs=result.model_kwargs,
            sample_shape=tuple(leaf.shape[: len(sample_dims)]),
        )
        self._samples = samples
        self._sample_dims = list(sample_dims)
        self._sample_stats = {} if sample_stats is None else sample_stats

    @property
    def sample_dims(self) -> list[str]:
        return self._sample_dims

    def get_samples(self, seed=None, **kwargs):
        return self._samples

    def get_sample_stats(self, **kwargs) -> dict[str, np.ndarray]:
        return {k: np.asarray(jax.device_get(v)) for k, v in self._sample_stats.items()}
