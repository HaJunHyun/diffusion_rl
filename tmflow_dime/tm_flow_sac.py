"""Beta-FREE TM-AMDP: gradient-free MaxEnt (SAC) with a flow policy, Tilt-Matching-faithful.

Key change vs tm_flow_ti_trainer.py: NO net conditioning on the tilt level (TM does not do
it). The velocity net is v_theta(z, s, t); the tilt is advanced by the training loop. Each
actor update = ONE value-only ITM/covariance step of the CURRENT policy toward the soft-
Boltzmann e^{Q_soft/alpha}, with potential R = Q/alpha - log pi (MaxEnt projection: tilting
the current policy by e^{R} lands exactly on e^{Q/alpha}). Bounded by the Girsanov-justified
w_t = 2t/(1-t) velocity trust region (dual lambda). Critic = SAC soft backup with the flow's
exact log pi via the CNF divergence. Stochasticity from Z_0 only. Zeros-init => uniform
initial policy (the MaxEnt prior) for free, so no beta=0 boundary loss is needed.
"""
import math
import argparse
import numpy as np
import jax
import jax.numpy as jnp
import optax
import flax.linen as nn

jax.config.update("jax_enable_x64", False)

from diffusion.flow_policy import matched_constants, erf_squash

SIGMA_MIN, SIGMA_MAX = 0.1, 2.0


def fourier_embed(x, n_freq):
    freqs = math.pi * (1.0 + jnp.arange(n_freq, dtype=x.dtype))
    ang = x * freqs
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


class VNet(nn.Module):                       # beta-free velocity v(z, obs, t)
    action_dim: int
    hidden: int = 256
    n_layers: int = 3
    n_freq: int = 16

    @nn.compact
    def __call__(self, z, obs, t):
        h = jnp.concatenate([z, obs, fourier_embed(t, self.n_freq)], axis=-1)
        for _ in range(self.n_layers):
            h = nn.gelu(nn.Dense(self.hidden)(h))
        return nn.Dense(self.action_dim, kernel_init=nn.initializers.zeros)(h)


class CriticMLP(nn.Module):
    hidden: int = 256
    layers: int = 2

    @nn.compact
    def __call__(self, obs, act):
        h = jnp.concatenate([obs, act], axis=-1)
        for _ in range(self.layers):
            h = nn.gelu(nn.Dense(self.hidden)(h))
        return nn.Dense(1)(h)[..., 0]


def q_min(critic, p1, p2, obs, act):
    return jnp.minimum(critic.apply(p1, obs, act), critic.apply(p2, obs, act))


def erf_logdet(z, k):
    return jnp.sum(math.log(2.0 * k / math.sqrt(math.pi)) - (k ** 2) * (z ** 2), axis=-1)


def gaussian_logprob(z, std):
    return jnp.sum(-0.5 * (z / std) ** 2 - math.log(std) - 0.5 * math.log(2.0 * math.pi), axis=-1)


def ode_sample(net, params, obs, key, adim, n_steps, base_std):
    B = obs.shape[0]
    z = base_std * jax.random.normal(key, (B, adim))
    dt = 1.0 / n_steps
    for i in range(n_steps):
        v = jnp.clip(net.apply(params, z, obs, jnp.full((B, 1), i * dt)), -10.0, 10.0)
        z = z + dt * v
    return z


def flow_logp(net, params, obs, key, adim, n_steps, base_std, k):
    """a=erf(k Z_1) and exact log pi(a) via instantaneous divergence (Hutchinson). Returns (a, logp, z1)."""
    B = obs.shape[0]
    keys = jax.random.split(key, n_steps + 1)
    z = base_std * jax.random.normal(keys[0], (B, adim))
    logp = gaussian_logprob(z, base_std)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = jnp.full((B, 1), i * dt)
        eps = jax.random.rademacher(keys[i + 1], (B, adim)).astype(z.dtype)
        v, jvp_e = jax.jvp(lambda zz: net.apply(params, zz, obs, t), (z,), (eps,))
        z = z + dt * jnp.clip(v, -10.0, 10.0)
        logp = logp - dt * jnp.sum(eps * jvp_e, axis=-1)
    a = erf_squash(z, k)
    logp = logp - erf_logdet(z, k)
    return a, logp, z


def flow_softvalue(net, fp, critic, p1, p2, obs, key, *, K, alpha, base_std, k, adim, ode_steps):
    B = obs.shape[0]
    obs_rep = jnp.repeat(obs, K, axis=0)
    a, logp, _ = flow_logp(net, fp, obs_rep, key, adim, ode_steps, base_std, k)
    logp = jnp.clip(logp, -20.0, 20.0)
    soft = q_min(critic, p1, p2, obs_rep, a) - alpha * logp
    return jnp.mean(soft.reshape(B, K), axis=1)


def make_env(name):
    import gymnasium as gym
    return gym.make(name)


def flat_obs(o):
    if isinstance(o, dict):
        return np.concatenate([np.asarray(v).ravel() for v in o.values()]).astype(np.float32)
    return np.asarray(o, dtype=np.float32).ravel()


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
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--tr_eps", type=float, default=0.5)
    ap.add_argument("--lam_lr", type=float, default=0.02)
    ap.add_argument("--lam_max", type=float, default=20.0)
    ap.add_argument("--step_size", type=float, default=0.1)   # ITM tilt step h per actor update
    args = ap.parse_args()

    base_std, k = matched_constants(SIGMA_MIN, SIGMA_MAX)
    env = make_env(args.env); eval_env = make_env(args.env)
    o0, _ = env.reset(seed=0)
    od = flat_obs(o0).shape[0]; ad = env.action_space.shape[0]
    print(f"env={args.env} obs={od} act={ad} base_std={base_std:.3f} k={k:.3f} (BETA-FREE, step={args.step_size})")

    key = jax.random.PRNGKey(0)
    net = VNet(action_dim=ad); critic = CriticMLP()
    key, kf, kc1, kc2 = jax.random.split(key, 4)
    do = jnp.zeros((2, od)); da = jnp.zeros((2, ad))
    fparams = net.init(kf, jnp.zeros((2, ad)), do, jnp.zeros((2, 1)))
    p1 = critic.init(kc1, do, da); p2 = critic.init(kc2, do, da)
    tf, tp1, tp2 = fparams, p1, p2

    fopt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4)); fst = fopt.init(fparams)
    c1opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(3e-4)); c1st = c1opt.init(p1)
    c2opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(3e-4)); c2st = c2opt.init(p2)

    GAMMA, TAU, ALPHA = 0.99, 0.005, args.alpha
    K_TI, ODE, BATCH = 4, 5, 256
    lam = jnp.array(0.0); TR_EPS, LAM_LR, LAM_MAX, STEP = args.tr_eps, args.lam_lr, args.lam_max, args.step_size
    rb = Replay(100_000, od, ad); rng = np.random.default_rng(0)

    @jax.jit
    def critic_update(p1, p2, c1st, c2st, tf, tp1, tp2, batch, key):
        o, a, r, no, d = batch
        Vn = flow_softvalue(net, tf, critic, tp1, tp2, no, key, K=K_TI, alpha=ALPHA,
                            base_std=base_std, k=k, adim=ad, ode_steps=ODE)
        tgt = jax.lax.stop_gradient(r + GAMMA * (1 - d) * Vn)
        def closs(p):
            return jnp.mean((critic.apply(p, o, a) - tgt) ** 2)
        l1, g1 = jax.value_and_grad(closs)(p1); l2, g2 = jax.value_and_grad(closs)(p2)
        u1, c1s = c1opt.update(g1, c1st); u2, c2s = c2opt.update(g2, c2st)
        return optax.apply_updates(p1, u1), optax.apply_updates(p2, u2), c1s, c2s, l1 + l2

    @jax.jit
    def actor_update(fparams, fst, old_f, p1, p2, lam, obs, key):
        B = obs.shape[0]
        k1, k2, k3 = jax.random.split(key, 3)
        # endpoints + log pi of the CURRENT policy (the tilt base), all stop-grad
        a1, logp1, x1 = flow_logp(net, jax.lax.stop_gradient(fparams), obs, k1, ad, ODE, base_std, k)
        a1 = jax.lax.stop_gradient(a1); x1 = jax.lax.stop_gradient(x1)
        logp1 = jnp.clip(jax.lax.stop_gradient(logp1), -20.0, 20.0)
        q = q_min(critic, p1, p2, obs, a1)
        R = q / ALPHA - logp1                                  # tilt potential: pi*e^{R} = e^{Q/alpha}
        R_c = jnp.clip(R - jnp.mean(R), -20.0, 20.0)
        x0 = base_std * jax.random.normal(k2, x1.shape)
        t = jax.random.uniform(k3, (B, 1), minval=1e-4, maxval=1 - 1e-4)
        zt = (1 - t) * x0 + t * x1
        dot = x1 - x0
        v_cur = net.apply(jax.lax.stop_gradient(fparams), zt, obs, t)
        y = v_cur + STEP * R_c[:, None] * (dot - v_cur)        # one first-order ITM/covariance step
        def aloss(p):
            vp = net.apply(p, zt, obs, t)
            v_old = net.apply(jax.lax.stop_gradient(old_f), zt, obs, t)
            tm = 0.5 * jnp.mean(jnp.sum((vp - jax.lax.stop_gradient(y)) ** 2, -1))
            # Girsanov path-KL trust region (linear interpolant): w_t = 2t/(1-t)
            wt = jnp.clip(2.0 * t[:, 0] / (1.0 - t[:, 0]), 0.0, 20.0)
            tr = 0.5 * jnp.mean(wt * jnp.sum((vp - v_old) ** 2, -1))
            return tm + jax.lax.stop_gradient(lam) * (tr - TR_EPS), (tm, tr)
        (l, (tm, tr)), g = jax.value_and_grad(aloss, has_aux=True)(fparams)
        u, fst = fopt.update(g, fst); fparams = optax.apply_updates(fparams, u)
        lam = jnp.clip(lam + LAM_LR * (tr - TR_EPS), 0.0, LAM_MAX)
        return fparams, fst, lam, tm, tr

    @jax.jit
    def act(fparams, obs, key):
        z = ode_sample(net, fparams, obs[None], key, ad, ODE, base_std)
        return erf_squash(z, k)[0]

    def evaluate(fparams, n=5):
        rets = []
        for e in range(n):
            o, _ = eval_env.reset(seed=1000 + e); done = False; R = 0.0
            while not done:
                ke = jax.random.PRNGKey(e * 7919 + int(R) + 1)
                a = np.asarray(act(fparams, jnp.asarray(flat_obs(o)), ke))
                o, rr, te, tu, _ = eval_env.step(np.clip(a, -1, 1)); done = te or tu; R += rr
            rets.append(R)
        return float(np.mean(rets))

    o, _ = env.reset(seed=0); o = flat_obs(o)
    rets_log = []; tm = tr = 0.0
    for step in range(args.steps):
        key, ka = jax.random.split(key)
        a = env.action_space.sample() if step < 1000 else np.asarray(act(fparams, jnp.asarray(o), ka))
        a = np.clip(a, -1, 1)
        no, r, term, trunc, _ = env.step(a); nof = flat_obs(no)
        rb.add(o, a, r, nof, float(term)); o = nof
        if term or trunc:
            o, _ = env.reset(); o = flat_obs(o)

        if step >= 1000:
            key, kk = jax.random.split(key)
            batch = tuple(jnp.asarray(x) for x in rb.sample(BATCH, rng))
            p1, p2, c1st, c2st, closs = critic_update(p1, p2, c1st, c2st, tf, tp1, tp2, batch, kk)
            key, ku = jax.random.split(key)
            fparams, fst, lam, tm, tr = actor_update(fparams, fst, tf, p1, p2, lam, batch[0], ku)
            tp1 = optax.incremental_update(p1, tp1, TAU)
            tp2 = optax.incremental_update(p2, tp2, TAU)
            tf = optax.incremental_update(fparams, tf, TAU)

        if step % 2000 == 0 and step > 0:
            er = evaluate(fparams); rets_log.append((step, er))
            print(f"  step {step:>6} eval {er:8.2f} closs {float(closs):8.3f} "
                  f"tm {float(tm):.3f} tr {float(tr):.3f} lam {float(lam):.2f}", flush=True)

    print("eval curve:", [(s, round(r, 1)) for s, r in rets_log])
    print("beta-free tm_flow_sac done.")


if __name__ == "__main__":
    main()
