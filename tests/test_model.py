import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax.flatten_util import ravel_pytree
from numpyro.infer.util import initialize_model
from scipy import stats

import numpyro_blackjax_samplers as nbs
from numpyro_blackjax_samplers import compile_model

Y = jnp.array([0.3, -1.2, 2.1, 0.8, 1.5])
COUNTS = jnp.array([3, 5, 2])


def real_model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    with numpyro.plate("data", y.shape[0]):
        numpyro.sample("y", dist.Normal(mu, 1.0), obs=y)


def positive_model(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(2.0))
    with numpyro.plate("data", y.shape[0]):
        numpyro.sample("y", dist.Normal(mu, sigma), obs=y)


def simplex_model(counts):
    p = numpyro.sample("p", dist.Dirichlet(jnp.ones(3)))
    numpyro.sample("counts", dist.Multinomial(10, p), obs=counts)


def bounded_model(y):
    a = numpyro.sample("a", dist.Uniform(-2.0, 5.0))
    b = numpyro.sample("b", dist.Beta(2.0, 3.0))
    numpyro.sample("y", dist.Normal(a * b, 1.0), obs=y)


def factor_model(y):
    theta = numpyro.sample("theta", dist.Uniform(-4.0, 4.0).expand([2]).to_event(1))
    numpyro.factor("loglike", -0.5 * jnp.sum((y[:2] - theta) ** 2))


def deterministic_model(y):
    log_s = numpyro.sample("log_s", dist.Normal(0.0, 1.0))
    s = numpyro.deterministic("s", jnp.exp(log_s))
    numpyro.sample("y", dist.Normal(0.0, s), obs=y)


def dependent_support_model(y):
    hi = numpyro.sample("hi", dist.LogNormal(0.0, 0.5))
    x = numpyro.sample("x", dist.Uniform(0.0, hi))
    numpyro.sample("y", dist.Normal(x, 1.0), obs=y)


MODELS = {
    "real": (real_model, (Y,)),
    "positive": (positive_model, (Y,)),
    "simplex": (simplex_model, (COUNTS,)),
    "bounded": (bounded_model, (Y,)),
    "factor": (factor_model, (Y,)),
    "deterministic": (deterministic_model, (Y,)),
    "dependent_support": (dependent_support_model, (Y,)),
}


def random_positions(compiled, n, seed=0):
    """Random unconstrained points with the structure of the prototype."""
    keys = jax.random.split(jax.random.key(seed), n)

    def one(key):
        flat, unravel = ravel_pytree(compiled.prototype)
        return unravel(2.0 * jax.random.normal(key, flat.shape))

    return [one(k) for k in keys]


@pytest.fixture(params=sorted(MODELS))
def case(request):
    model, args = MODELS[request.param]
    return model, args, compile_model(model, args)


def test_split_sums_to_negative_potential(case):
    model, args, compiled = case
    potential_fn = initialize_model(
        jax.random.key(1), model, model_args=args
    ).potential_fn
    for z in random_positions(compiled, 8):
        total = compiled.logprior_fn(z) + compiled.loglikelihood_fn(z)
        np.testing.assert_allclose(total, -potential_fn(z), rtol=1e-12, atol=1e-12)


def test_gradients_are_finite(case):
    _, _, compiled = case
    for z in random_positions(compiled, 4):
        for fn in (compiled.logprior_fn, compiled.loglikelihood_fn):
            grad = ravel_pytree(jax.grad(fn)(z))[0]
            assert jnp.all(jnp.isfinite(grad))


def test_functions_jit_and_vmap(case):
    _, _, compiled = case
    positions = compiled.sample_prior(jax.random.key(2), 16)
    for fn in (compiled.logprior_fn, compiled.loglikelihood_fn):
        out = jax.jit(jax.vmap(fn))(positions)
        assert out.shape == (16,)
        assert jnp.all(jnp.isfinite(out))


def test_jacobian_terms_are_on_the_prior_side():
    compiled = compile_model(bounded_model, (Y,))
    assert set(compiled.prior_sites) == {"a", "b", "_a_log_det", "_b_log_det"}
    assert compiled.likelihood_sites == ("y",)


def test_factor_defaults_to_likelihood():
    compiled = compile_model(factor_model, (Y,))
    assert compiled.likelihood_sites == ("loglike",)
    assert "_theta_log_det" in compiled.prior_sites


def test_logprior_is_normalised_in_unconstrained_space():
    # If a Jacobian leaked to the likelihood side, exp(logprior) would not
    # integrate to one over the unconstrained line.
    def model():
        numpyro.sample("x", dist.Uniform(-2.0, 5.0))
        numpyro.factor("loglike", jnp.zeros(()))

    compiled = compile_model(model)
    grid = jnp.linspace(-40.0, 40.0, 200_001)
    density = jnp.exp(jax.vmap(lambda u: compiled.logprior_fn({"x": u}))(grid))
    np.testing.assert_allclose(jnp.trapezoid(density, grid), 1.0, rtol=1e-8)


def tagged_factor_model(y):
    x = numpyro.sample("x", dist.Normal(0.0, 5.0))
    with numpyro.handlers.infer_config(config_fn=lambda site: {"smc_role": "prior"}):
        numpyro.factor("extra_prior", -0.5 * (x - 1.0) ** 2)
    numpyro.sample("y", dist.Normal(x, 1.0), obs=y)


def test_smc_role_tag_is_ignored():
    # The tag was an override, removed before the first release. A factor is
    # always likelihood, so the prior stays samplable.
    compiled = compile_model(tagged_factor_model, (Y,))
    assert set(compiled.likelihood_sites) == {"extra_prior", "y"}
    z = {"x": jnp.asarray(0.4)}
    np.testing.assert_allclose(
        compiled.logprior_fn(z), dist.Normal(0.0, 5.0).log_prob(0.4), rtol=1e-12
    )
    assert compiled.sample_prior(jax.random.key(0), 4)["x"].shape == (4,)


@pytest.mark.parametrize(
    "build",
    [
        lambda: compile_model(real_model, (Y,), prior_factor_sites=("y",)),
        lambda: nbs.ChEES(real_model, prior_factor_sites=("y",)),
        lambda: nbs.AdjustedMCLMC(real_model, prior_factor_sites=("y",)),
        lambda: nbs.TemperedSMC(real_model, prior_factor_sites=("y",)),
        lambda: nbs.NestedSampling(real_model, prior_factor_sites=("y",)),
    ],
    ids=["compile_model", "ChEES", "AdjustedMCLMC", "TemperedSMC", "NestedSampling"],
)
def test_prior_factor_sites_is_not_accepted(build):
    with pytest.raises(TypeError, match="prior_factor_sites"):
        build()


def test_sample_prior_matches_the_prior():
    compiled = compile_model(bounded_model, (Y,))
    positions = compiled.sample_prior(jax.random.key(3), 4000)
    assert positions["a"].shape == (4000,)
    samples = compiled.constrain(positions)
    assert (
        stats.kstest(np.asarray(samples["a"]), stats.uniform(-2.0, 7.0).cdf).pvalue
        > 1e-3
    )
    assert (
        stats.kstest(np.asarray(samples["b"]), stats.beta(2.0, 3.0).cdf).pvalue > 1e-3
    )


def test_sample_prior_with_dependent_support():
    compiled = compile_model(dependent_support_model, (Y,))
    samples = compiled.constrain(compiled.sample_prior(jax.random.key(4), 2000))
    assert jnp.all(samples["x"] > 0.0)
    assert jnp.all(samples["x"] < samples["hi"])
    ratio = np.asarray(samples["x"] / samples["hi"])
    assert stats.kstest(ratio, stats.uniform(0.0, 1.0).cdf).pvalue > 1e-3


def test_constrain_returns_deterministic_sites_in_support():
    compiled = compile_model(deterministic_model, (Y,))
    samples = compiled.constrain(compiled.sample_prior(jax.random.key(5), 50))
    assert set(samples) == {"log_s", "s"}
    np.testing.assert_allclose(samples["s"], jnp.exp(samples["log_s"]))

    simplex = compile_model(simplex_model, (COUNTS,))
    p = simplex.constrain(simplex.sample_prior(jax.random.key(6), 50))["p"]
    assert p.shape == (50, 3)
    np.testing.assert_allclose(p.sum(-1), 1.0, rtol=1e-12)


def test_site_slices_follow_ravel_order():
    compiled = compile_model(positive_model, (Y,))
    simplex = compile_model(simplex_model, (COUNTS,))
    assert simplex.dim == 2  # a 3-simplex has two unconstrained dimensions
    for c in (compiled, simplex):
        flat, _ = ravel_pytree(c.prototype)
        assert flat.shape == (c.dim,)
        for name, sl in c.site_slices.items():
            np.testing.assert_array_equal(flat[sl], jnp.ravel(c.prototype[name]))


@pytest.mark.parametrize("bad", [-jnp.inf, jnp.nan, jnp.inf])
def test_nonfinite_likelihood_is_sanitised(bad):
    def model():
        x = numpyro.sample("x", dist.Normal(0.0, 1.0))
        numpyro.factor("loglike", jnp.where(x > 0.0, -(x**2), bad))

    compiled = compile_model(model)
    inside, outside = {"x": jnp.asarray(0.5)}, {"x": jnp.asarray(-0.5)}
    np.testing.assert_allclose(compiled.loglikelihood_fn(inside), -0.25)
    value = compiled.loglikelihood_fn(outside)
    assert jnp.isfinite(value) and value < -1e100
    # the tempered density at lambda = 0 must be the prior, not NaN
    tempered = compiled.logprior_fn(outside) + 0.0 * value
    np.testing.assert_allclose(tempered, dist.Normal(0.0, 1.0).log_prob(-0.5))


def test_discrete_latent_raises():
    def model():
        k = numpyro.sample("k", dist.Bernoulli(0.3))
        numpyro.sample("y", dist.Normal(k, 1.0), obs=0.2)

    with pytest.raises(Exception, match=r"[Dd]iscrete|enumerat|funsor"):
        compile_model(model)


def test_improper_prior_compiles_but_cannot_be_sampled():
    def model(y):
        x = numpyro.sample("x", dist.ImproperUniform(dist.constraints.real, (), ()))
        numpyro.sample("y", dist.Normal(x, 1.0), obs=y)

    compiled = compile_model(model, (Y,))
    assert jnp.isfinite(compiled.loglikelihood_fn(compiled.prototype))
    with pytest.raises(ValueError, match="improper prior"):
        compiled.sample_prior(jax.random.key(0), 4)
