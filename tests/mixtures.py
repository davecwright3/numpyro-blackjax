r"""Gaussian-mixture likelihoods with analytic posteriors, for multimodal tests.

Prior :math:`x \sim N(0, s_0^2 I)`, likelihood
:math:`L(x) = \sum_k w_k N(x; \mu_k, \sigma_k^2 I)`. Then

- :math:`Z = \sum_k w_k N(\mu_k; 0, (s_0^2 + \sigma_k^2) I)`,
- the posterior is a Gaussian mixture with weights
  :math:`\propto w_k N(\mu_k; 0, (s_0^2 + \sigma_k^2) I)`, means
  :math:`\mu_k s_0^2 / (s_0^2 + \sigma_k^2)` and variances
  :math:`\sigma_k^2 s_0^2 / (s_0^2 + \sigma_k^2)`.

``Mixture.make`` chooses the likelihood weights :math:`w_k` so that the
*posterior* mode weights are the requested ones.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import logsumexp


@dataclasses.dataclass(frozen=True)
class Mixture:
    means: np.ndarray  # (K, d) likelihood component means
    sigmas: np.ndarray  # (K,) likelihood component widths
    log_w: np.ndarray  # (K,) log likelihood weights (sum to 1)
    prior_sd: float

    @classmethod
    def make(
        cls,
        dim: int,
        posterior_weights,
        *,
        separation: float = 8.0,
        sigmas: float | list[float] = 0.2,
        prior_sd: float = 5.0,
    ):
        """Two modes at +-separation/2 along a fixed random unit vector, or K
        modes at distance separation/2 from the origin in random directions."""
        posterior_weights = np.asarray(posterior_weights, float)
        k = len(posterior_weights)
        sigmas = np.broadcast_to(np.asarray(sigmas, float), (k,)).copy()
        rng = np.random.default_rng(1234)
        if k == 2:
            u = rng.normal(size=dim)
            u /= np.linalg.norm(u)
            means = np.stack([u, -u]) * separation / 2
        else:
            raw = rng.normal(size=(k, dim))
            raw /= np.linalg.norm(raw, axis=1, keepdims=True)
            means = raw * separation / 2
        # posterior weight_k is proportional to w_k * N(mu_k; 0, (s0^2 + s_k^2) I)
        log_evidence_k = np.array(
            [_log_normal_iso(means[j], prior_sd**2 + sigmas[j] ** 2) for j in range(k)]
        )
        log_w = np.log(posterior_weights) - log_evidence_k
        log_w -= np.logaddexp.reduce(log_w)
        return cls(means, sigmas, log_w, float(prior_sd))

    @property
    def dim(self):
        return self.means.shape[1]

    @property
    def num_modes(self):
        return len(self.sigmas)

    def _log_components(self):
        s0 = self.prior_sd**2
        return self.log_w + np.array(
            [
                _log_normal_iso(self.means[j], s0 + self.sigmas[j] ** 2)
                for j in range(self.num_modes)
            ]
        )

    @property
    def log_Z(self) -> float:
        return float(np.logaddexp.reduce(self._log_components()))

    @property
    def posterior_weights(self) -> np.ndarray:
        lc = self._log_components()
        return np.exp(lc - np.logaddexp.reduce(lc))

    @property
    def posterior_means(self) -> np.ndarray:
        s0 = self.prior_sd**2
        return self.means * (s0 / (s0 + self.sigmas**2))[:, None]

    @property
    def posterior_sds(self) -> np.ndarray:
        s0 = self.prior_sd**2
        return np.sqrt(self.sigmas**2 * s0 / (s0 + self.sigmas**2))

    def loglikelihood(self, x):
        means = jnp.asarray(self.means)
        sig = jnp.asarray(self.sigmas)
        d = self.dim
        sq = jnp.sum((x[..., None, :] - means) ** 2, -1)
        log_comp = (
            jnp.asarray(self.log_w)
            - 0.5 * sq / sig**2
            - d * jnp.log(sig)
            - 0.5 * d * jnp.log(2 * jnp.pi)
        )
        return logsumexp(log_comp, -1)

    def model(self):
        x = numpyro.sample(
            "x", dist.Normal(0.0, self.prior_sd).expand([self.dim]).to_event(1)
        )
        numpyro.factor("likelihood", self.loglikelihood(x))

    def assign(self, x):
        """Index of the nearest posterior mode, in units of its width."""
        z = (x[..., None, :] - self.posterior_means) / self.posterior_sds[:, None]
        return jnp.argmin(jnp.sum(z**2, -1), -1)

    def mode_fractions(self, x):
        """``x`` of shape (..., N, d) -> fractions of shape (..., K)."""
        labels = self.assign(x)
        return jnp.mean(labels[..., None] == jnp.arange(self.num_modes), -2)


def _log_normal_iso(x, var):
    x = np.asarray(x, float)
    d = x.shape[-1]
    return float(-0.5 * np.sum(x**2) / var - 0.5 * d * np.log(2 * np.pi * var))
