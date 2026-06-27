"""AMDP actor for the DIME off-policy framework — Scalable MaxEnt RL via (reciprocal)
Adjoint Matching (Thilges et al.). This is the *only* AMDP-specific code; it plugs into
DIME's replay buffer / distributional CrossQ critic / temperature dual / dm_control / eval
unchanged. The DIME score net (PISGRADNet) is reused verbatim as the drift u_theta.

Policy SDE (Dirac prior):  dX_tau = sigma(tau) u_theta(X_tau,s,tau) dtau + sigma(tau) dB,
                           X_0 = 0,  tau in [0,1],  geometric sigma.
Action:                    a = erf(k X_1),  k = 1/sqrt(2 sbar1),  sbar_tau^2 = int_0^tau sigma^2.
Entropy LB (Eq.16):        L_ENT = -E[ int 1/2 ||u||^2 dtau ] + log 2   (erf gives the log2 baseline)
AMDP loss (Eq.15):         1/2 || u_theta(X_tau,s,tau) - sigma(tau)(1/alpha) grad_{X1} Q ||^2,
                           grad_{X1} Q = erf'(k X1) (.) grad_a Q,   X_tau ~ reciprocal bridge.
Trust region (Eq.18):      1/2 || u_theta - u_old ||^2 <= eps  (L2-on-drift, dual lambda)

The math mirrors the validated nnx implementation in trudi/src/networks/amdp_actor.py;
here it is expressed as pure functions that take `score_apply(fwd_params, x, obs, t, tgt)`
so it can be unit-tested independently of DIME's TrainState wiring.

DIME-compatibility: `amdp_sample` returns the same 6-tuple as diffusion/od/od_sampling.py
`sample`, with running_costs = -L_ENT so DIME's soft Bellman (entr_bon = -(1-d) g a *
(next run+sto+term) = +(1-d) g a * L_ENT) and its temperature update work unchanged
(set DIME target_entropy = -amdp_ent_target).
"""
import math

import jax
import jax.numpy as jnp

# AMDP actor hyperparameters, set once at AMDP._setup_model time. update_actor (whose
# signature is fixed by DIME's inherited _train) reads them here as static Python values.
_AMDP = {"action_dim": None, "num_steps": 16, "sigma_min": 0.1, "sigma_max": 2.0}


# -- geometric noise schedule (sigma_min .. sigma_max over tau in [0,1]) --------
def _log_ratio(sigma_min, sigma_max):
    return math.log(sigma_max / sigma_min)


def sigma_fn(tau, sigma_min, sigma_max):
    return sigma_min * (sigma_max / sigma_min) ** tau


def sigma_bar_sq(tau, sigma_min, sigma_max):
    # int_0^tau sigma^2(t) dt for geometric sigma^2(t) = sigma_min^2 (sigma_max/sigma_min)^{2t}
    lr = _log_ratio(sigma_min, sigma_max)
    return sigma_min**2 * ((sigma_max / sigma_min) ** (2.0 * tau) - 1.0) / (2.0 * lr)


def squash_k(sigma_min, sigma_max):
    sbar1 = sigma_bar_sq(1.0, sigma_min, sigma_max)
    return 1.0 / math.sqrt(2.0 * sbar1)


def _drift(score_apply, fwd_params, obs, x, t):
    """u_theta(x, obs, t). t is [..., 1] in [0,1]. The 4th PISGRADNet arg (target_score)
    is unused when use_target_score=False; pass zeros so the signature matches either way."""
    return score_apply(fwd_params, x, obs, t, jnp.zeros_like(x))


# -- controlled rollout: action + terminal latent + entropy LB ------------------
def amdp_rollout(score_apply, fwd_params, obs, key, *, action_dim, num_steps, sigma_min,
                 sigma_max, deterministic=False):
    """Euler-Maruyama from X_0 = 0. Returns (action=erf(k X_1), X_1, L_ENT, x_t) where
    L_ENT = -int 1/2 ||u||^2 dtau + log2 (Eq.16). x_t stacks the squashed trajectory
    (shape [num_steps+1, *batch, dim]) for logging parity with DIME."""
    k = squash_k(sigma_min, sigma_max)
    batch = obs.shape[:-1]
    x = jnp.zeros((*batch, action_dim))
    kin = jnp.zeros(batch)
    dt = 1.0 / num_steps
    traj = [x]
    for n in range(num_steps):
        tau = n / num_steps
        st = sigma_fn(tau, sigma_min, sigma_max)
        t = jnp.full((*batch, 1), tau, dtype=jnp.float32)
        u = _drift(score_apply, fwd_params, obs, x, t)
        kin = kin + 0.5 * jnp.sum(u**2, axis=-1) * dt
        x = x + st * u * dt
        if not deterministic:
            key, zk = jax.random.split(key)
            x = x + st * math.sqrt(dt) * jax.random.normal(zk, x.shape)
        traj.append(x)
    action = jax.scipy.special.erf(k * x)
    ent_lb = -kin + math.log(2.0)
    x_t = jnp.stack(traj, axis=0)
    x_t = x_t.at[-1].set(action)
    return action, x, ent_lb, x_t


# -- DIME-compatible sampler (used by eval + critic next-action) ----------------
def amdp_sample(key, model_state, params, obs, stop_grad=False, *,
                action_dim, num_steps, sigma_min, sigma_max):
    """Matches diffusion/od/od_sampling.py `sample` 6-tuple. running_costs = -L_ENT."""
    score_apply = model_state.apply_fn[0]
    fwd_params = params["params"]["fwd_params"]
    action, x1, ent_lb, x_t = amdp_rollout(
        score_apply, fwd_params, obs, key,
        action_dim=action_dim, num_steps=num_steps, sigma_min=sigma_min, sigma_max=sigma_max,
        deterministic=False,
    )
    # DIME's sampler returns per-sample costs as [batch, 1] (its log_w starts as zeros(1));
    # match that so the soft-Bellman entropy term broadcasts to [batch, n_atoms].
    running_costs = (-ent_lb)[..., None]  # = -L_ENT, shape [batch, 1]
    zeros = jnp.zeros_like(running_costs)
    return action, running_costs, zeros, zeros, x_t, None


# -- AMDP regression objective + L2 trust region (per-sample) -------------------
def amdp_objective(score_apply, fwd_params, fwd_params_old, obs, x1, grad_a_Q, alpha, key, *,
                   num_steps, sigma_min, sigma_max):
    """Returns (amdp_mse[B], tr_l2[B]). x1 and grad_a_Q are stop-gradient data; X_tau ~
    reciprocal bridge; only u_theta(fwd_params) is differentiated."""
    k = squash_k(sigma_min, sigma_max)
    sb1 = sigma_bar_sq(1.0, sigma_min, sigma_max)
    x1 = jax.lax.stop_gradient(x1)
    g_a = jax.lax.stop_gradient(grad_a_Q)
    tkey, bkey = jax.random.split(key)
    tau = jax.random.uniform(tkey, (*x1.shape[:-1], 1))
    sbt = sigma_bar_sq(tau, sigma_min, sigma_max)
    # reciprocal bridge X_tau | X_1  (Eq.44)
    mean = (sbt / sb1) * x1
    var = jnp.clip(sbt * (1.0 - sbt / sb1), 1e-8, None)
    xt = jax.lax.stop_gradient(mean + jnp.sqrt(var) * jax.random.normal(bkey, x1.shape))
    # Q-score target at terminal broadcast to tau:  sigma(tau) (1/alpha) grad_{X1} Q
    erf_prime = k * (2.0 / math.sqrt(math.pi)) * jnp.exp(-((k * x1) ** 2))
    g_x1 = erf_prime * g_a
    st = sigma_fn(tau, sigma_min, sigma_max)
    target = jax.lax.stop_gradient(st * (1.0 / alpha) * g_x1)
    u_new = _drift(score_apply, fwd_params, obs, xt, tau)
    u_old = jax.lax.stop_gradient(_drift(score_apply, fwd_params_old, obs, xt, tau))
    amdp_mse = 0.5 * jnp.sum((u_new - target) ** 2, axis=-1)
    tr_l2 = 0.5 * jnp.sum((u_new - u_old) ** 2, axis=-1)
    return amdp_mse, tr_l2
