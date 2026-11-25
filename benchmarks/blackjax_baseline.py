"""Blackjax's own adaptive tempered SMC on a compiled NumPyro model.

The baseline uses only Blackjax pieces, as a Blackjax user would write it:
``blackjax.smc.adaptive_tempered`` with fixed-length HMC. The diagonal inverse
mass matrix is the particle variance
(``smc.tuning.from_particles.inverse_mass_matrix_from_particles``). After each
step the step size moves by the gap between the step's mean acceptance and
0.8. Each move has ``ceil((pi/2) / step_size)`` integration steps, at most 64,
as in ``hmc_mutation``.

Blackjax's step order is resample, move at the old temperature, then
reweight. Tuning therefore uses the particles of the previous step, and the
final particles are weighted, so the run resamples them once at the end.
"""

import math

import blackjax
import jax
import jax.numpy as jnp
from blackjax.smc import adaptive_tempered, resampling
from blackjax.smc.tuning.from_particles import inverse_mass_matrix_from_particles

from numpyro_blackjax_samplers import compile_model


def run_blackjax(
    model,
    rng_key,
    *,
    num_particles,
    num_runs,
    num_mcmc_steps=5,
    target_ess=0.9,
    max_steps=500,
    target_acceptance=0.8,
):
    compiled = compile_model(model)
    prior_key, run_key = jax.random.split(rng_key)
    particles = compiled.sample_prior(prior_key, num_runs * num_particles)
    particles = jax.tree.map(
        lambda x: x.reshape((num_runs, num_particles) + x.shape[1:]), particles
    )

    def hmc_step(
        key, state, logdensity, inverse_mass_matrix, step_size, num_integration_steps
    ):
        return blackjax.hmc.build_kernel()(
            key,
            state,
            logdensity,
            step_size,
            inverse_mass_matrix,
            num_integration_steps,
        )

    kernel = adaptive_tempered.build_kernel(
        compiled.logprior_fn,
        compiled.loglikelihood_fn,
        hmc_step,
        blackjax.hmc.init,
        resampling.systematic,
        target_ess,
    )

    def params(particles, log_step_size):
        eps = jnp.exp(log_step_size)
        steps = jnp.clip(jnp.ceil((math.pi / 2) / eps), 1, 64).astype(jnp.int32)
        # a leading axis of length 1 shares each value across all particles
        return dict(
            inverse_mass_matrix=inverse_mass_matrix_from_particles(particles)[None],
            step_size=eps[None],
            num_integration_steps=steps[None],
        )

    def run_one(key, particles):
        key, final_key = jax.random.split(key)
        state = adaptive_tempered.init(particles)
        log_eps = jnp.log(jnp.asarray(compiled.dim**-0.25))

        def cond(c):
            i, s, *_ = c
            return (s.tempering_param < 1.0) & (i < max_steps)

        def body(c):
            i, s, log_eps, log_Z, grads = c
            p = params(s.particles, log_eps)
            s, info = kernel(jax.random.fold_in(key, i), s, num_mcmc_steps, p)
            acc = jnp.mean(info.update_info.acceptance_rate)
            log_eps = log_eps + (acc - target_acceptance)
            grads = grads + num_mcmc_steps * p["num_integration_steps"][0]
            return i + 1, s, log_eps, log_Z + info.log_likelihood_increment, grads

        n, s, _, log_Z, grads = jax.lax.while_loop(
            cond, body, (0, state, log_eps, jnp.zeros(()), jnp.zeros((), jnp.int32))
        )
        idx = resampling.systematic(final_key, s.weights, num_particles)
        final = jax.tree.map(lambda x: x[idx], s.particles)
        return final, log_Z, n, grads

    return jax.jit(jax.vmap(run_one))(jax.random.split(run_key, num_runs), particles)
