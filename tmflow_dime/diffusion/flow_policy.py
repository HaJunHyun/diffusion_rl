"""beta-conditioned FLOW policy for TM-AMDP / TMFlow, flax linen.

Replaces AMDP's controlled-SDE actor with a stochastic-interpolant FLOW:
    Z_0 ~ N(0, base_std^2 I),   dZ_t/dt = v_theta(Z_t, s, t, beta),   a = erf(k Z_1).
Stochasticity comes from Z_0 (no Brownian noise in sampling). beta conditions the tilt level
(the reference->Boltzmann annealing grid 0->1 in the actor's ITM sweep). Matched-erf:
base_std = sigma_bar_1, k = 1/(sqrt2 * base_std)  =>  erf(k * N(0,sigma_bar_1^2)) ~ Uniform(-1,1).

Provides: FlowVelocityNet, ode_sample, cfm_distill_loss, beta0_boundary_loss, and the
matched-erf squash constants (reused from amdp_sampling for consistency with AMDP).
"""
import math

import jax
import jax.numpy as jnp
import flax.linen as nn

from diffusion.od.amdp_sampling import sigma_bar_sq, squash_k


def matched_constants(sigma_min, sigma_max):
    base_std = math.sqrt(sigma_bar_sq(1.0, sigma_min, sigma_max))
    k = squash_k(sigma_min, sigma_max)
    assert abs(k - 1.0 / (math.sqrt(2.0) * base_std)) < 1e-6, (
        f"erf/ref mismatch: k={k}, 1/(sqrt2*base_std)={1/(math.sqrt(2)*base_std)}")
    return base_std, k


def fourier_embed(x, n_freq):
    # x: [..., 1] in [0,1] -> [..., 2*n_freq]
    freqs = math.pi * (1.0 + jnp.arange(n_freq, dtype=x.dtype))
    ang = x * freqs
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


class FlowVelocityNet(nn.Module):
    action_dim: int
    hidden: int = 256
    n_layers: int = 3
    n_freq: int = 16

    @nn.compact
    def __call__(self, z, obs, t, beta):
        te = fourier_embed(t, self.n_freq)
        be = fourier_embed(beta, self.n_freq)
        h = jnp.concatenate([z, obs, te, be], axis=-1)
        for _ in range(self.n_layers):
            h = nn.gelu(nn.Dense(self.hidden)(h))
        # near-zero init so the initial velocity is small
        return nn.Dense(self.action_dim, kernel_init=nn.initializers.zeros)(h)


def erf_squash(x, k):
    return jax.scipy.special.erf(k * x)


def inv_erf_squash(a, k):
    return jax.scipy.special.erfinv(jnp.clip(a, -0.999, 0.999)) / k


def ode_sample(net, params, obs, key, beta, action_dim, n_steps, base_std):
    """Euler-integrate dz/dt = v(z,obs,t,beta) from z0 ~ N(0, base_std^2). Returns latent z1."""
    B = obs.shape[0]
    z = base_std * jax.random.normal(key, (B, action_dim))
    dt = 1.0 / n_steps
    bcol = jnp.full((B, 1), beta)
    for i in range(n_steps):
        t = jnp.full((B, 1), i * dt)
        z = z + dt * net.apply(params, z, obs, t, bcol)
    return z


def _vp_coeffs(t):
    """VP interpolant coeffs (a,b,adot,bdot); local copy to avoid a circular import with flow_sampling."""
    hp = (math.pi / 2.0) * t
    return jnp.cos(hp), jnp.sin(hp), -(math.pi / 2.0) * jnp.sin(hp), (math.pi / 2.0) * jnp.cos(hp)


def cfm_distill_loss(net, params, key, x1_latent, obs, base_std, interpolant="vp"):
    """Independent CFM at beta=1: regress v(z_t,obs,t,1) -> the interpolant velocity. x1_latent are
    the pre-squash endpoints of the source (AMDP) policy. VP (default) makes the warm-start path
    consistent with the VP entropy surrogate; linear keeps the original (x1-x0) target."""
    k1, k2 = jax.random.split(key)
    B = x1_latent.shape[0]
    x0 = base_std * jax.random.normal(k1, x1_latent.shape)
    t = jax.random.uniform(k2, (B, 1), minval=1e-4, maxval=1 - 1e-4)
    if interpolant == "vp":
        at, bt, adt, bdt = _vp_coeffs(t)
        zt = at * x0 + bt * x1_latent
        target = adt * x0 + bdt * x1_latent
    else:  # linear
        zt = (1 - t) * x0 + t * x1_latent
        target = x1_latent - x0
    pred = net.apply(params, zt, obs, t, jnp.ones((B, 1)))
    return 0.5 * jnp.mean(jnp.sum((pred - target) ** 2, axis=-1))


def beta0_boundary_loss(net, params, key, obs, action_dim, base_std, interpolant="vp"):
    """At beta=0 the endpoint is rho_ref. For the VP interpolant the reference velocity is EXACTLY 0
    (target = zeros); for the linear interpolant it is c(t) z, c(t)=(2t-1)/((1-t)^2+t^2). Anchors the
    base so the tilt bootstrap is consistent with the interpolant the algorithm actually uses."""
    k1, k2, k3 = jax.random.split(key, 3)
    B = obs.shape[0]
    x0 = base_std * jax.random.normal(k1, (B, action_dim))
    x1 = base_std * jax.random.normal(k2, (B, action_dim))
    t = jax.random.uniform(k3, (B, 1), minval=1e-4, maxval=1 - 1e-4)
    if interpolant == "vp":
        at, bt, _, _ = _vp_coeffs(t)
        zt = at * x0 + bt * x1
        target = jnp.zeros_like(zt)          # VP reference velocity v_{t,0} == 0
    else:  # linear
        zt = (1 - t) * x0 + t * x1
        target = ((2 * t - 1) / ((1 - t) ** 2 + t ** 2)) * zt
    pred = net.apply(params, zt, obs, t, jnp.zeros((B, 1)))
    return 0.5 * jnp.mean(jnp.sum((pred - target) ** 2, axis=-1))
