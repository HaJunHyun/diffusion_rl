"""Flow actor + helpers for TMFlow (= DIME with a beta-conditioned FLOW actor learned by
value-only tilt matching; soft value by a divergence-free companion-SDE entropy surrogate --
NO CNF divergence, NO Hutchinson trace). Mirrors the role of amdp_sampling.py for AMDP, but the
actor is a NEW net (FlowVelocityNet, beta-conditioned) that REPLACES DIME's score-net (no beta).

Conventions: Z_0 ~ N(0, base_std^2); ODE dz/dt = v(z,obs,t,beta) (Euler, N steps); a = erf(k Z_1).
Stochasticity from Z_0 only. Matched-erf: base_std = sigma_bar_1, k = 1/(sqrt2 base_std) =>
beta=0 flow outputs Uniform(-1,1). DIME sampler interface (used for rollout/eval + as the
single-action API): (key, actor_state, params, observations, stop_grad) ->
(action, run_costs, sto_costs, terminal_costs, latents, v_t)  [costs are 0; the entropy
surrogate carries the soft-value entropy term].
"""
import math
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from diffusion.flow_policy import FlowVelocityNet, matched_constants, erf_squash

# module-level holder published by TMFlow._setup_model (fixed-signature jitted fns read this)
_TMFLOW = {
    "action_dim": None, "num_steps": 5, "sigma_min": 0.1, "sigma_max": 2.0,
    "base_std": None, "k": None,
    "alpha": 1.0,
    "n_beta_act": 11, "k_act": 8,
    # --- interpolant / ITM / trust-region (document: standard ITM, VP interpolant) ---
    "interpolant": "vp",        # "vp" (cos/sin, v_ref=0) or "linear" (c(t)z boundary)
    "center_reward": True,      # subtract per-state baseline from R before exp (document's centering CV)
    "itm_exact": True,          # exact e^{h*Rbar} tilt (vs first-order 1+h*Rbar)
    "tilt_clip": 5.0,           # clamp h*Rbar in the exponent (prevents overflow)
    "use_velocity_tr": False,   # OPTIONAL velocity-space TR (document makes it optional; off by default)
    "vtr_lambda": 1.0,          # coefficient if use_velocity_tr
    "b0_coef": 1.0,             # weight of the v(beta=0)=0 anchor (VP reference velocity)
    # --- divergence-free entropy surrogate (companion-SDE path-ELBO) ---
    "ent_eps": 0.05,            # t-clip for 2/sigma_t^2 = (2/pi)tan(pi t/2) (singular at t->1)
    "cv_c": 1.0,                # (vestigial) standard ITM only now; kept so configs don't break
    # --- PURE documentation mode: single NON-conditioned net (beta=1), iterative refinement ---
    "pure_doc": False,          # True = doc-exact (no beta-conditioning, no sweep, no b0 anchor)
    "pure_h": 0.2,              # per-update tilt step h (one ITM step/update, accumulates over updates)
    "det_z0": False,
}


def setup_constants(action_dim, num_steps, sigma_min, sigma_max, **extra):
    base_std, k = matched_constants(sigma_min, sigma_max)
    _TMFLOW.update(action_dim=int(action_dim), num_steps=int(num_steps),
                   sigma_min=float(sigma_min), sigma_max=float(sigma_max),
                   base_std=float(base_std), k=float(k))
    _TMFLOW.update(**extra)
    return base_std, k


def apply_v(actor_state, params, z, obs, t, beta):
    """v_theta(z, obs, t, beta) via the flow net stored in actor_state.apply_fn."""
    return actor_state.apply_fn({"params": params}, z, obs, t, beta)


def vp_interp(t):
    """Variance-preserving (trig) stochastic interpolant coefficients.
        I_t = a_t z + b_t y,   a_t=cos(pi t/2), b_t=sin(pi t/2),   a_t^2+b_t^2 = 1.
    Because a^2+b^2 is constant, the reference (lambda=0) velocity v_{t,0}=E[Idot|I_t] is
    IDENTICALLY ZERO (a_dot a + b_dot b = 1/2 d/dt(a^2+b^2) = 0). So the beta=0 boundary is
    just v=0 -- no c(t)z anchor (that was an artifact of the *linear* interpolant, a^2+b^2!=1).
    Returns (a, b, a_dot, b_dot)."""
    hp = (math.pi / 2.0) * t
    a = jnp.cos(hp); b = jnp.sin(hp)
    a_dot = -(math.pi / 2.0) * jnp.sin(hp); b_dot = (math.pi / 2.0) * jnp.cos(hp)
    return a, b, a_dot, b_dot


def linear_interp(t):
    """Linear interpolant I_t=(1-t)z + t y (a^2+b^2 != 1 => v_{t,0}=c(t)z != 0). Kept for ablation."""
    a = 1.0 - t; b = t
    a_dot = -jnp.ones_like(t); b_dot = jnp.ones_like(t)
    return a, b, a_dot, b_dot


INTERP = {"vp": vp_interp, "linear": linear_interp}


def ode_latents(actor_state, params, obs, key, beta, n_steps, base_std, adim):
    """Euler-integrate the flow at tilt level beta; return (z1, latents[N+1, B, adim])."""
    B = obs.shape[0]
    z = base_std * jax.random.normal(key, (B, adim))
    dt = 1.0 / n_steps
    bcol = jnp.full((B, 1), beta)          # beta may be a traced scalar (TI/actor beta-grid)
    lat = [z]
    for i in range(n_steps):
        tcol = jnp.full((B, 1), i * dt)
        z = z + dt * apply_v(actor_state, params, z, obs, tcol, bcol)
        lat.append(z)
    return z, jnp.stack(lat, axis=0)


def companion_sde_weight(t, ent_eps):
    """2/sigma_t^2 for the VP companion SDE: sigma_t^2 = pi*cot(pi t/2) => 2/sigma_t^2 = (2/pi)*tan(pi t/2).
    Shape-preserving (scalar or [B,1]). t clipped to [ent_eps, 1-ent_eps] (the weight is singular at
    t->1, where sigma_t->0). Used IDENTICALLY by the entropy surrogate and the actor velocity TR."""
    tc = jnp.clip(t, ent_eps, 1.0 - ent_eps)
    return (2.0 / math.pi) * jnp.tan(0.5 * math.pi * tc)


def flow_action_entropy(actor_state, params, obs, key, beta, adim, n_steps, base_std, k, ent_eps):
    """Sample a = erf(k Y_1) along the flow ODE AND the DIVERGENCE-FREE entropy lower bound
    (companion-SDE / AMDP path-ELBO; b_0=0 for the VP reference):
        H_lb = d*log2 - int_0^1 (2/sigma_t^2) ||b_theta(t,Y_t)||^2 dt,   sigma_t^2 = pi*cot(pi t/2).
    2/sigma_t^2 = (2/pi) tan(pi t/2) blows up as t->1 (sigma_t->0 at the deterministic endpoint),
    so t is clipped to [ent_eps, 1-ent_eps] (ent_eps is a real hyperparameter). No divergence, no
    beta-grid -- just the flow's own velocity along the ODE it already integrates."""
    B = obs.shape[0]
    z = base_std * jax.random.normal(key, (B, adim))
    dt = 1.0 / n_steps
    bcol = jnp.full((B, 1), beta)
    energy = jnp.zeros((B,))
    for i in range(n_steps):
        t = i * dt
        w = companion_sde_weight(jnp.asarray(t, dtype=jnp.float32), ent_eps)   # SAME VP weight as actor TR
        b = apply_v(actor_state, params, z, obs, jnp.full((B, 1), t), bcol)
        energy = energy + w * jnp.sum(b ** 2, axis=-1) * dt
        z = z + dt * b
    return erf_squash(z, k), adim * math.log(2.0) - energy


def flow_sample(key, actor_state, params, observations, stop_grad=False):
    """DIME sampler interface at beta=1 (the deployed policy). Costs are 0 (TI handles entropy)."""
    A = _TMFLOW["action_dim"]; N = _TMFLOW["num_steps"]
    base_std = _TMFLOW["base_std"]; k = _TMFLOW["k"]
    z0_scale = 0.0 if _TMFLOW.get("det_z0", False) else base_std   # det eval: Z_0=0 (central trajectory)
    z1, lat = ode_latents(actor_state, params, observations, key, 1.0, N, z0_scale, A)
    if stop_grad:
        z1 = jax.lax.stop_gradient(z1)
    action = jnp.nan_to_num(erf_squash(z1, k), nan=0.0)   # guard: NaN action -> 0 (avoid physics crash)
    zero = jnp.zeros((observations.shape[0], 1))
    return action, zero, zero, zero, lat, zero


def flow_actor_init(key, cfg, a_dim, obs_dim):
    """Build the FlowVelocityNet + its TrainState (clip + adam). Returns (net, state)."""
    H = int(cfg.alg.actor.get("flow_hidden", 256))
    L = int(cfg.alg.actor.get("flow_layers", 3))
    net = FlowVelocityNet(action_dim=int(a_dim), hidden=H, n_layers=L)
    z = jnp.zeros((2, int(a_dim))); obs = jnp.zeros((2, int(obs_dim)))
    t = jnp.zeros((2, 1)); b = jnp.zeros((2, 1))
    variables = net.init(key, z, obs, t, b)
    lr = float(cfg.alg.optimizer.lr_actor)
    state = TrainState.create(
        apply_fn=net.apply,
        params=variables["params"],
        tx=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr)),
    )
    return net, state


# ----------------------------- shared numeric helpers -------------------------
def trap_weights(n):
    bg = jnp.linspace(0.0, 1.0, n)
    w = jnp.zeros((n,))
    w = w.at[0].set(0.5 * (bg[1] - bg[0])).at[-1].set(0.5 * (bg[-1] - bg[-2]))
    if n > 2:
        w = w.at[1:-1].set(0.5 * (bg[2:] - bg[:-2]))
    return bg, w


def two_hot(scalar, v_min, v_max, n_atoms):
    """Two-hot projection of a scalar onto [v_min,v_max] atoms -> [..., n_atoms]."""
    dz = (v_max - v_min) / (n_atoms - 1)
    b = jnp.clip((scalar - v_min) / dz, 0.0, n_atoms - 1)
    l = jnp.floor(b); u = l + 1.0
    wl = u - b; wu = b - l
    li = jnp.clip(l, 0, n_atoms - 1).astype(jnp.int32)
    ui = jnp.clip(u, 0, n_atoms - 1).astype(jnp.int32)
    return jax.nn.one_hot(li, n_atoms) * wl[..., None] + jax.nn.one_hot(ui, n_atoms) * wu[..., None]


def critic_q_min(qf_state, params, batch_stats, obs, act, z_atoms, dropout_key):
    """Mean Q = min over the two distributional critics of sum(prob * atoms). Value-only."""
    qf = qf_state.apply_fn({"params": params, "batch_stats": batch_stats},
                           obs, act, rngs={"dropout": dropout_key}, train=False)
    q1 = jnp.sum(qf[0] * z_atoms, axis=-1)
    q2 = jnp.sum(qf[1] * z_atoms, axis=-1)
    return jnp.minimum(q1, q2)
