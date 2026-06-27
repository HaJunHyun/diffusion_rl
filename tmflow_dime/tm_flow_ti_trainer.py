"""Phase 2: end-to-end tm_flow_ti off-policy actor-critic (self-contained, JAX/flax).

Validates the full algorithm in one debuggable loop:
  actor : beta-conditioned FLOW (flow_policy.FlowVelocityNet), ODE sampler, a=erf(k Z_1)
  actor update : value-only beta-sweep TILT MATCHING + beta=0 boundary + velocity trust region (dual)
  critic: scalar double-Q (MSE), target = r + gamma(1-d) * V_TI(s')
  V_TI  : thermodynamic-integration soft value (no running_costs, no ∇Q, no log pi)

Smoke task: dm_control/cartpole-balance. Goal of the smoke: runs end-to-end, eval finite,
return climbs above the random baseline. (Distributional-CrossQ DIME integration for the
fair AMDP head-to-head is the next step.)
"""
import math
import argparse
import numpy as np
import jax
import jax.numpy as jnp
import optax
import flax.linen as nn

jax.config.update("jax_enable_x64", False)

from diffusion.flow_policy import (
    FlowVelocityNet, matched_constants, erf_squash, ode_sample, beta0_boundary_loss,
)

SIGMA_MIN, SIGMA_MAX = 0.1, 2.0

# distributional (categorical / C51-style) critic support — the DIME critic representation
V_MIN, V_MAX, N_ATOMS = 0.0, 150.0, 51
Z_ATOMS = jnp.linspace(V_MIN, V_MAX, N_ATOMS)
DELTA_Z = (V_MAX - V_MIN) / (N_ATOMS - 1)


def two_hot(scalar):
    """Two-hot (HL-Gauss delta) projection of a scalar onto Z_ATOMS -> [..., N_ATOMS]."""
    b = jnp.clip((scalar - V_MIN) / DELTA_Z, 0.0, N_ATOMS - 1)
    l = jnp.floor(b); u = l + 1.0
    wl = u - b; wu = b - l                      # weights from unclipped u (handles top atom)
    li = jnp.clip(l, 0, N_ATOMS - 1).astype(jnp.int32)
    ui = jnp.clip(u, 0, N_ATOMS - 1).astype(jnp.int32)
    return jax.nn.one_hot(li, N_ATOMS) * wl[..., None] + jax.nn.one_hot(ui, N_ATOMS) * wu[..., None]


# ----------------------------- critic -----------------------------------------
class CriticMLP(nn.Module):
    hidden: int = 256
    layers: int = 2

    @nn.compact
    def __call__(self, obs, act):
        h = jnp.concatenate([obs, act], axis=-1)
        for _ in range(self.layers):
            h = nn.gelu(nn.Dense(self.hidden)(h))
        return nn.Dense(N_ATOMS)(h)               # categorical logits over Z_ATOMS


def q_dist(critic, p, obs, act):
    return jax.nn.softmax(critic.apply(p, obs, act), axis=-1)


def q_min(critic, p1, p2, obs, act):
    """Mean Q = min over the two categorical critics of sum(prob * atoms). Value-only."""
    q1 = jnp.sum(q_dist(critic, p1, obs, act) * Z_ATOMS, axis=-1)
    q2 = jnp.sum(q_dist(critic, p2, obs, act) * Z_ATOMS, axis=-1)
    return jnp.minimum(q1, q2)


# ----------------------------- flow log-density (CNF) + SAC soft value ----------
def erf_logdet(z, k):
    per = math.log(2.0 * k / math.sqrt(math.pi)) - (k ** 2) * (z ** 2)
    return jnp.sum(per, axis=-1)


def gaussian_logprob(z, std):
    per = -0.5 * (z / std) ** 2 - math.log(std) - 0.5 * math.log(2.0 * math.pi)
    return jnp.sum(per, axis=-1)


def flow_logp(net, params, obs, key, beta, adim, n_steps, base_std, k):
    """Sample a=erf(k Z_1) from the flow AND its exact log pi(a) via the instantaneous
    divergence (continuous change of variables; Hutchinson trace). Stochasticity from Z_0."""
    B = obs.shape[0]
    keys = jax.random.split(key, n_steps + 1)
    z = base_std * jax.random.normal(keys[0], (B, adim))
    logp = gaussian_logprob(z, base_std)            # log rho_0(Z_0)
    dt = 1.0 / n_steps
    bcol = jnp.full((B, 1), beta)
    for i in range(n_steps):
        t = jnp.full((B, 1), i * dt)
        eps = jax.random.rademacher(keys[i + 1], (B, adim)).astype(z.dtype)
        v, jvp_e = jax.jvp(lambda zz: net.apply(params, zz, obs, t, bcol), (z,), (eps,))
        div = jnp.sum(eps * jvp_e, axis=-1)          # eps^T (dv/dz) eps ~ tr(dv/dz) = div v
        z = z + dt * v
        logp = logp - dt * div                       # d log rho = - div v dt
    a = erf_squash(z, k)
    logp = logp - erf_logdet(z, k)                   # change of var through the squash
    return a, logp


def flow_softvalue(net, fparams, critic, p1, p2, obs, key, *, beta, K, alpha,
                   base_std, k, adim, ode_steps):
    """SAC soft value V(s) = E_{a~pi}[ Q(s,a) - alpha log pi(a) ]  (no TI; flow density is exact)."""
    B = obs.shape[0]
    obs_rep = jnp.repeat(obs, K, axis=0)
    a, logp = flow_logp(net, fparams, obs_rep, key, beta, adim, ode_steps, base_std, k)
    # SAC-style: clamp the (unbounded near the squash boundary) entropy term for stability
    logp = jnp.clip(logp, -20.0, 20.0)
    soft = q_min(critic, p1, p2, obs_rep, a) - alpha * logp
    return jnp.mean(soft.reshape(B, K), axis=1)


# ----------------------------- TI soft value ----------------------------------
def trap_w(bg):
    bg = np.asarray(bg); w = np.zeros_like(bg)
    w[0] = 0.5 * (bg[1] - bg[0]); w[-1] = 0.5 * (bg[-1] - bg[-2])
    if len(bg) > 2:
        w[1:-1] = 0.5 * (bg[2:] - bg[:-2])
    return w


def ti_soft_value(flow, fparams, critic, p1, p2, obs, key, *, beta_grid, K, alpha,
                  base_std, k, adim, ode_steps):
    B = obs.shape[0]
    bg = np.asarray(beta_grid); w = trap_w(bg)
    # Drop the alpha*d*log2 log-volume constant: it is state-independent (policy-irrelevant,
    # cancels in centered R_c) but ACCUMULATES ~alpha*d*log2/(1-gamma) over the bootstrap and
    # would saturate the categorical atoms. Backup becomes the standard soft-max (LogMeanExp).
    V = jnp.zeros((B,))
    obs_rep = jnp.repeat(obs, K, axis=0)
    for b, wb in zip(bg, w):
        key, sk = jax.random.split(key)
        x = ode_sample(flow, fparams, obs_rep, sk, float(b), adim, ode_steps, base_std)
        q = q_min(critic, p1, p2, obs_rep, erf_squash(x, k))      # [B*K]
        V = V + float(wb) * jnp.mean(q.reshape(B, K), axis=1)
    return V


# ----------------------------- env --------------------------------------------
def make_env(name):
    import gymnasium as gym
    env = gym.make(name)
    return env


def flat_obs(o):
    if isinstance(o, dict):
        return np.concatenate([np.asarray(v).ravel() for v in o.values()]).astype(np.float32)
    return np.asarray(o, dtype=np.float32).ravel()


# ----------------------------- replay -----------------------------------------
class Replay:
    def __init__(self, cap, od, ad):
        self.cap = cap; self.i = 0; self.full = False
        self.o = np.zeros((cap, od), np.float32); self.a = np.zeros((cap, ad), np.float32)
        self.r = np.zeros(cap, np.float32); self.no = np.zeros((cap, od), np.float32)
        self.d = np.zeros(cap, np.float32)

    def add(self, o, a, r, no, d):
        j = self.i % self.cap
        self.o[j], self.a[j], self.r[j], self.no[j], self.d[j] = o, a, r, no, d
        self.i += 1; self.full = self.full or self.i >= self.cap

    def sample(self, n, rng):
        hi = self.cap if self.full else self.i
        idx = rng.integers(0, hi, n)
        return (self.o[idx], self.a[idx], self.r[idx], self.no[idx], self.d[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="dm_control/cartpole-balance")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--policy_delay", type=int, default=1)
    ap.add_argument("--tr_eps", type=float, default=1.0)
    ap.add_argument("--lam_lr", type=float, default=1e-3)
    ap.add_argument("--lam_max", type=float, default=20.0)
    ap.add_argument("--warmstart_steps", type=int, default=0)   # pathwise Q-max warm-start, then value-only
    args = ap.parse_args()

    base_std, k = matched_constants(SIGMA_MIN, SIGMA_MAX)
    env = make_env(args.env); eval_env = make_env(args.env)
    o0, _ = env.reset(seed=0)
    od = flat_obs(o0).shape[0]; ad = env.action_space.shape[0]
    print(f"env={args.env}  obs_dim={od}  act_dim={ad}  base_std={base_std:.3f} k={k:.3f}")

    key = jax.random.PRNGKey(0)
    flow = FlowVelocityNet(action_dim=ad)
    critic = CriticMLP()
    key, kf, kc1, kc2 = jax.random.split(key, 4)
    dummy_o = jnp.zeros((2, od)); dummy_a = jnp.zeros((2, ad))
    fparams = flow.init(kf, jnp.zeros((2, ad)), dummy_o, jnp.zeros((2, 1)), jnp.zeros((2, 1)))
    p1 = critic.init(kc1, dummy_o, dummy_a); p2 = critic.init(kc2, dummy_o, dummy_a)
    tf, tp1, tp2 = fparams, p1, p2  # targets

    fopt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4)); fst = fopt.init(fparams)
    c1opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(3e-4)); c1st = c1opt.init(p1)
    c2opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(3e-4)); c2st = c2opt.init(p2)

    GAMMA, TAU, ALPHA = 0.99, 0.005, args.alpha
    BG_TI = list(np.linspace(0, 1, 9))
    BG_ACT = list(np.linspace(0.0, 1.0, 11))     # finer actor grid (delta_beta=0.1; issue-C fix)
    K_TI, ODE, BATCH = 4, 5, 256
    K_ACT = 8                      # actions sampled per state for the per-state advantage tilt
    lam = jnp.array(0.0); TR_EPS, LAM_LR, LAM_MAX = args.tr_eps, args.lam_lr, args.lam_max
    DELTA = float(BG_ACT[1] - BG_ACT[0]); B0COEF = 1.0
    rb = Replay(100_000, od, ad); rng = np.random.default_rng(0)

    @jax.jit
    def critic_update(p1, p2, c1st, c2st, tf, tp1, tp2, batch, key):
        o, a, r, no, d = batch
        # DERIVATIVE-FREE soft value: thermodynamic integration (value-only Q evals along
        # the tilt-matching beta-path). No Hutchinson / no divergence (cf. CNF log pi).
        Vn = ti_soft_value(flow, tf, critic, tp1, tp2, no, key, beta_grid=BG_TI, K=K_TI,
                           alpha=ALPHA, base_std=base_std, k=k, adim=ad, ode_steps=ODE)
        tgt_dist = jax.lax.stop_gradient(two_hot(r + GAMMA * (1 - d) * Vn))   # distributional target
        def closs(p):                                                        # categorical cross-entropy
            logp = jax.nn.log_softmax(critic.apply(p, o, a), axis=-1)
            return -jnp.mean(jnp.sum(tgt_dist * logp, axis=-1))
        l1, g1 = jax.value_and_grad(closs)(p1); l2, g2 = jax.value_and_grad(closs)(p2)
        u1, c1st2 = c1opt.update(g1, c1st); u2, c2st2 = c2opt.update(g2, c2st)
        return optax.apply_updates(p1, u1), optax.apply_updates(p2, u2), c1st2, c2st2, l1 + l2

    @jax.jit
    def actor_update(fparams, fst, old_f, p1, p2, lam, obs, key):
        source = fparams  # frozen within the (jitted) call
        def one_stage(carry, beta_m):
            fparams, fst, lam, key = carry
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            B0 = obs.shape[0]
            obs_r = jnp.repeat(obs, K_ACT, axis=0)            # K actions per state
            B = B0 * K_ACT
            x1 = ode_sample(flow, jax.lax.stop_gradient(source), obs_r, k1, beta_m, ad, ODE, base_std)
            a1 = erf_squash(x1, k)
            q = q_min(critic, p1, p2, obs_r, a1)
            qk = q.reshape(B0, K_ACT)
            adv = (qk - jnp.mean(qk, axis=1, keepdims=True)) / ALPHA   # PER-STATE advantage A(s,a)=Q-V(s)
            r_c = jnp.clip(adv.reshape(B), -20.0, 20.0)
            x0 = base_std * jax.random.normal(k2, x1.shape)
            t = jax.random.uniform(k3, (B, 1), minval=1e-4, maxval=1 - 1e-4)
            zt = (1 - t) * x0 + t * x1
            dot = x1 - x0
            beta_next = beta_m + DELTA
            v_beta = flow.apply(jax.lax.stop_gradient(source), zt, obs_r, t, jnp.full((B, 1), beta_m))
            y = v_beta + DELTA * r_c[:, None] * (dot - v_beta)
            def aloss(p):
                vp = flow.apply(p, zt, obs_r, t, jnp.full((B, 1), beta_next))
                v_old = flow.apply(jax.lax.stop_gradient(old_f), zt, obs_r, t, jnp.full((B, 1), beta_next))
                tm = 0.5 * jnp.mean(jnp.sum((vp - jax.lax.stop_gradient(y)) ** 2, -1))
                # AMDP-justified trust region = Girsanov path-KL of the flow's SDE realization:
                # w_t = 2t/(1-t) (linear interpolant), clipped for the t->1 degeneracy.
                wt = jnp.clip(2.0 * t[:, 0] / (1.0 - t[:, 0]), 0.0, 20.0)
                tr = 0.5 * jnp.mean(wt * jnp.sum((vp - v_old) ** 2, -1))
                b0 = beta0_boundary_loss(flow, p, k4, obs_r, ad, base_std)
                return tm + jax.lax.stop_gradient(lam) * (tr - TR_EPS) + B0COEF * b0, (tm, tr)
            (l, (tm, tr)), g = jax.value_and_grad(aloss, has_aux=True)(fparams)
            u, fst = fopt.update(g, fst); fparams = optax.apply_updates(fparams, u)
            lam = jnp.clip(lam + LAM_LR * (tr - TR_EPS), 0.0, LAM_MAX)
            return (fparams, fst, lam, key), (tm, tr, jnp.mean(jnp.abs(r_c)))
        (fparams, fst, lam, key), (tms, trs, advs) = jax.lax.scan(
            one_stage, (fparams, fst, lam, key), jnp.array(BG_ACT[:-1]))
        return fparams, fst, lam, jnp.mean(tms), jnp.mean(trs), jnp.mean(advs)

    @jax.jit
    def pathwise_actor(fparams, fst, p1, p2, obs, key):
        # WARM-START ONLY: pathwise (backprop-through-ODE) Q-maximization to manufacture a good
        # init (the gradient actor we normally avoid) + beta=0 boundary. Then we switch to the
        # value-only tilt to test whether a good init makes adv>0 and unblocks fine-tuning.
        k1, k2 = jax.random.split(key)
        def aloss(p):
            x1 = ode_sample(flow, p, obs, k1, 1.0, ad, ODE, base_std)
            q = q_min(critic, p1, p2, obs, erf_squash(x1, k))
            b0 = beta0_boundary_loss(flow, p, k2, obs, ad, base_std)
            return -jnp.mean(q) + B0COEF * b0
        _, g = jax.value_and_grad(aloss)(fparams)
        u, fst = fopt.update(g, fst); fparams = optax.apply_updates(fparams, u)
        return fparams, fst

    @jax.jit
    def act(fparams, obs, key):
        z = ode_sample(flow, fparams, obs[None], key, 1.0, ad, ODE, base_std)
        return erf_squash(z, k)[0]

    def evaluate(fparams, n=5):
        rets = []
        for e in range(n):
            o, _ = eval_env.reset(seed=1000 + e); done = False; R = 0.0
            while not done:
                key_e = jax.random.PRNGKey(e * 7919 + int(R) + 1)
                a = np.asarray(act(fparams, jnp.asarray(flat_obs(o)), key_e))
                o, rr, term, trunc, _ = eval_env.step(np.clip(a, -1, 1)); done = term or trunc; R += rr
            rets.append(R)
        return float(np.mean(rets))

    o, _ = env.reset(seed=0); o = flat_obs(o)
    ep_ret = 0.0; rets_log = []; tm = tr = adv = 0.0
    for step in range(args.steps):
        key, ka = jax.random.split(key)
        if step < 1000:
            a = env.action_space.sample()
        else:
            a = np.asarray(act(fparams, jnp.asarray(o), ka))
        a = np.clip(a, -1, 1)
        no, r, term, trunc, _ = env.step(a); nof = flat_obs(no)
        rb.add(o, a, r, nof, float(term)); ep_ret += r
        o = nof
        if term or trunc:
            o, _ = env.reset(); o = flat_obs(o); ep_ret = 0.0

        if step >= 1000:
            key, kk = jax.random.split(key)
            batch = tuple(jnp.asarray(x) for x in rb.sample(BATCH, rng))
            p1, p2, c1st, c2st, closs = critic_update(p1, p2, c1st, c2st, tf, tp1, tp2, batch, kk)
            if step % args.policy_delay == 0:
                key, ku = jax.random.split(key)
                if step < args.warmstart_steps:                       # pathwise warm-start phase
                    fparams, fst = pathwise_actor(fparams, fst, p1, p2, batch[0], ku)
                    tm = tr = adv = 0.0
                else:                                                 # value-only tilt-matching phase
                    fparams, fst, lam, tm, tr, adv = actor_update(fparams, fst, tf, p1, p2, lam,
                                                                  batch[0], ku)
            tp1 = optax.incremental_update(p1, tp1, TAU)
            tp2 = optax.incremental_update(p2, tp2, TAU)
            tf = optax.incremental_update(fparams, tf, TAU)

        if step % 2000 == 0 and step > 0:
            er = evaluate(fparams)
            rets_log.append((step, er))
            print(f"  step {step:>6}  eval_return {er:8.2f}  critic_loss {float(closs):8.3f} "
                  f"tm {float(tm):.3f} tr {float(tr):.3f} lam {float(lam):.2f} adv {float(adv):.3f}", flush=True)

    print("eval curve:", [(s, round(r, 1)) for s, r in rets_log])
    print("Phase-2 smoke: end-to-end tm_flow_ti ran; check eval_return climbs above random.")


if __name__ == "__main__":
    main()
