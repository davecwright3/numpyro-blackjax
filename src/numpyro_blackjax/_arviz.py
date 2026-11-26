"""Adapters that let ``arviz.from_numpyro`` read this package's results."""

from __future__ import annotations

import jax
import numpy as np
from arviz_base.io_numpyro import NumPyroInferenceAdapter

from numpyro_blackjax.results import MCMCResult


class MCMCResultAdapter(NumPyroInferenceAdapter):
    """An :class:`~numpyro_blackjax.MCMCResult` as ``arviz.from_numpyro`` reads it.

    ArviZ calls ``get_samples()`` without arguments and expects draws grouped
    by chain, so this adapter groups them.
    """

    def __init__(self, result: MCMCResult):
        if result.model is None:
            raise ValueError("The result does not hold the model it was run on.")
        super().__init__(
            result,
            model=result.model,
            model_args=result.model_args,
            model_kwargs=result.model_kwargs,
            sample_shape=(result.num_chains, result.num_samples),
        )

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
