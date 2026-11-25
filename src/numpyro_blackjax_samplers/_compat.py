"""The private NumPyro API this package depends on, isolated in one place.

NumPyro's own ``potential_energy`` evaluates a model at unconstrained values
by substituting ``_unconstrain_reparam``. For each latent site with a
non-trivial support, ``_unconstrain_reparam`` maps the unconstrained value
through ``biject_to(support)`` and records the log-abs-det-Jacobian as an
observed ``numpyro.factor`` site named ``"_{name}_log_det"``.

The prior and likelihood split needs per-site log-probabilities with the
Jacobian terms kept separate, and no public NumPyro function returns them.
This module was checked against NumPyro 0.22.0 (``numpyro/infer/util.py``).
If NumPyro changes this helper, this module is the only place to update.
"""

from numpyro.infer.util import _unconstrain_reparam as unconstrain_reparam

__all__ = ["jacobian_site_name", "unconstrain_reparam"]


def jacobian_site_name(site_name: str) -> str:
    """Name of the factor site ``unconstrain_reparam`` records for ``site_name``."""
    return f"_{site_name}_log_det"
