"""progress_bar=True draws bars without changing the draws."""

import jax
import numpy as np
from test_mcmc import gaussian

from numpyro_blackjax_samplers import ChEES, PersistentSMC, TemperedSMC


def test_chees_bar_leaves_draws_unchanged(capsys):
    def run(bar):
        return ChEES(gaussian, num_chains=16, num_warmup=100, num_samples=20, init="uniform",
                     progress_bar=bar).run(jax.random.key(0))

    with_bar, without = run(True), run(False)
    np.testing.assert_array_equal(np.asarray(with_bar.positions["x"]),
                                  np.asarray(without.positions["x"]))
    err = capsys.readouterr().err
    for label in ("ChEES warmup 1", "ChEES warmup 2", "sampling"):
        assert label in err


def test_smc_bars(capsys):
    TemperedSMC(gaussian, num_particles=128, num_independent_runs=2,
                progress_bar=True).run(jax.random.key(0))
    PersistentSMC(gaussian, num_particles=128, progress_bar=True).run(jax.random.key(0))
    err = capsys.readouterr().err
    assert "TemperedSMC run 0" in err and "TemperedSMC run 1" in err
    assert "PersistentSMC run 0" in err
