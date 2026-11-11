"""The private NumPyro API this package depends on, isolated in one place.

``_unconstrain_reparam`` is the substitute function NumPyro's own
``potential_energy`` uses to evaluate a model at unconstrained values. For each
latent site with a non-trivial support it maps the unconstrained value through
``biject_to(support)`` and records the log-abs-det-Jacobian as an observed
``numpyro.factor`` site named ``"_{name}_log_det"``.

There is no public equivalent that exposes per-site log-probabilities with the
Jacobian terms kept separate, which is what the prior/likelihood split needs.
Checked against NumPyro 0.22.0 (``numpyro/infer/util.py``). If NumPyro changes
this helper, this module is the only place to update.
"""

from numpyro.infer.util import _unconstrain_reparam as unconstrain_reparam

__all__ = ["unconstrain_reparam", "jacobian_site_name"]


def jacobian_site_name(site_name: str) -> str:
    """Name of the factor site ``unconstrain_reparam`` records for ``site_name``."""
    return f"_{site_name}_log_det"
