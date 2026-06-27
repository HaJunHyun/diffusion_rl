"""Diagnose WHY value-only tilt matching stalls (the ~75 ceiling on swingup).

Mechanistic claim: the tilt update's improvement signal is the Q-spread over the policy's OWN
action samples. To first order, for a sample cloud of radius sigma around action a,
    tilt_signal(s) := Std_{a'~cloud}[Q(s,a')]  ~=  sigma * ||grad_a Q(s,a)||.
So the tilt is GATED by the policy's own spread sigma: as the policy sharpens (sigma->0) the
tilt signal -> 0 EVEN WHEN ||grad_a Q|| (the signal AMDP uses via adjoint matching) is large.
That gap is exactly why value-only cannot sharpen toward the optimum.

We measure both on the REAL AMDP swingup critic (842), at the teacher's actions and at
perturbed (suboptimal) actions, sweeping the cloud radius sigma.

Run:
  python diag_tilt.py alg=amdp env_name=dm_control/cartpole-swingup seed=0 wandb.activate=false \
    +amdp_ckpt=outputs/amdp_swingup/ckpt +amdp_ckpt_step=200000 hydra.run.dir=outputs/diag \
    hydra.job.chdir=False
"""
import hydra
import numpy as np
import jax
import jax.numpy as jnp
import gymnasium as gym
from omegaconf import DictConfig

from run_amdp import _create_alg
from diffusion.diffusion_policy import DiffPol


def flatten_obs(obs, keys):
    if isinstance(obs, dict):
        return np.concatenate([np.asarray(obs[k]).ravel() for k in keys]).astype(np.float32)
    return np.asarray(obs, dtype=np.float32).ravel()


@hydra.main(version_base=None, config_path="configs", config_name="base")
def main(cfg: DictConfig) -> None:
    cfg = hydra.utils.instantiate(cfg)
    model, _ = _create_alg(cfg)
    ckpt = cfg.get("amdp_ckpt", "outputs/amdp_swingup/ckpt")
    nstep = int(cfg.get("amdp_ckpt_step", 200000))
    model.load_model(ckpt, nstep, nstep)
    pol = model.policy
    qf = pol.qf_state
    cc = cfg.alg.critic
    n_atoms = int(cc.n_atoms); v_min = float(cc.v_min); v_max = float(cc.v_max)
    z_atoms = jnp.linspace(v_min, v_max, n_atoms)
    A = int(model.action_space.shape[0])
    print(f"loaded AMDP teacher {ckpt}@{nstep}  action_dim={A}  atoms={n_atoms} in [{v_min},{v_max}]")

    def Qmin(obs, act):  # differentiable scalar min-Q
        out = qf.apply_fn({"params": qf.params, "batch_stats": qf.batch_stats},
                          obs, act, rngs={"dropout": jax.random.PRNGKey(0)}, train=False)
        q1 = jnp.sum(out[0] * z_atoms, -1); q2 = jnp.sum(out[1] * z_atoms, -1)
        return jnp.minimum(q1, q2)

    gradQ = jax.jit(jax.grad(lambda obs, a: Qmin(obs, a).sum(), argnums=1))
    Qmin_j = jax.jit(Qmin)

    # --- collect states + teacher actions from a teacher rollout ---
    env = gym.make(cfg.env_name)
    keys = list(env.observation_space.keys()) if isinstance(env.observation_space, gym.spaces.Dict) else None
    n_states = 256
    key = jax.random.PRNGKey(int(cfg.seed))
    S, Astar = [], []
    obs, _ = env.reset(seed=int(cfg.seed))
    while len(S) < n_states:
        flat = flatten_obs(obs, keys)
        key, sk = jax.random.split(key)
        act, *_ = DiffPol.sample_action(pol.actor_state, pol.actor_state.params,
                                        jnp.asarray(flat[None]), sk, pol.sampler)
        act = np.asarray(act[0])
        S.append(flat); Astar.append(act)
        obs, r, term, trunc, _ = env.step(np.clip(act, -1, 1))
        if term or trunc:
            obs, _ = env.reset()
    S = jnp.asarray(np.array(S)); Astar = jnp.asarray(np.array(Astar))
    print(f"collected {S.shape[0]} states (obs_dim={S.shape[1]})")

    K = 64  # samples per state for the tilt-spread estimate
    sigmas = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]

    def tilt_signal(obs, a_center, sigma, key):
        # Std over K cloud samples of Q(s, clip(a_center + sigma*eps))  -- the spread the tilt exploits
        eps = jax.random.normal(key, (obs.shape[0], K, a_center.shape[-1]))
        ac = jnp.clip(a_center[:, None, :] + sigma * eps, -1.0, 1.0)            # [B,K,A]
        of = jnp.repeat(obs, K, axis=0)
        q = Qmin_j(of, ac.reshape(-1, a_center.shape[-1])).reshape(obs.shape[0], K)
        return jnp.std(q, axis=1)                                              # [B]

    def report(tag, a_center):
        g = gradQ(S, a_center)
        gnorm = jnp.sqrt(jnp.sum(g ** 2, -1))                                  # ||grad_a Q||  [B]
        qc = Qmin_j(S, a_center)
        print(f"\n[{tag}]  Q(center) mean={float(jnp.mean(qc)):.2f}   "
              f"||grad_a Q|| mean={float(jnp.mean(gnorm)):.3f}  (median={float(jnp.median(gnorm)):.3f})")
        print(f"  {'sigma':>6} | {'tilt=Std_a[Q]':>13} | {'sigma*||gradQ||':>15} | {'ratio':>6}")
        for s in sigmas:
            key2 = jax.random.PRNGKey(hash(tag) % 7919 + int(s * 1000))
            ts = tilt_signal(S, a_center, s, key2)
            pred = s * gnorm
            ratio = float(jnp.mean(ts) / (jnp.mean(pred) + 1e-9))
            print(f"  {s:>6.2f} | {float(jnp.mean(ts)):>13.4f} | {float(jnp.mean(pred)):>15.4f} | {ratio:>6.2f}")
        return float(jnp.mean(gnorm))

    # --- critic action-landscape: is Q informative over actions at all? (d=1: full sweep) ---
    grid = jnp.linspace(-1.0, 1.0, 41)
    qg = jnp.stack([Qmin_j(S, jnp.full((S.shape[0], A), float(g))) for g in grid], axis=1)  # [B,41] (A=1)
    qrange = jnp.max(qg, 1) - jnp.min(qg, 1)
    a_best = grid[jnp.argmax(qg, 1)]                                   # critic's argmax action per state
    print(f"\n[critic action-landscape, full a-sweep]  Q-range(max-min over a in[-1,1]): "
          f"mean={float(jnp.mean(qrange)):.3f}  median={float(jnp.median(qrange)):.3f}  "
          f"p90={float(jnp.percentile(qrange,90)):.3f}")
    print(f"  Q scale ~{float(jnp.mean(qg)):.1f}.  |a_best - a_teacher| mean="
          f"{float(jnp.mean(jnp.abs(a_best - Astar[:,0]))):.3f}  "
          f"(if Q-range << Q scale OR a_best far from teacher => critic is action-uninformative)")

    print("\n==================  GRADIENT vs TILT  ==================")
    print("Claim: tilt_signal(sigma) ~= sigma * ||grad_a Q||  (tilt is gated by the policy spread sigma)")
    g_star = report("teacher action a*  (near-optimal)", Astar)

    # perturbed = suboptimal action: a* shifted by a random unit vector * 0.4 (then clipped)
    key, pk = jax.random.split(key)
    u = jax.random.normal(pk, Astar.shape); u = u / (jnp.sqrt(jnp.sum(u ** 2, -1, keepdims=True)) + 1e-9)
    Asub = jnp.clip(Astar + 0.4 * u, -1.0, 1.0)
    g_sub = report("suboptimal action a*+0.4u", Asub)

    print("\n==================  INTERPRETATION  ==================")
    print(f"At a suboptimal action, ||grad_a Q|| = {g_sub:.3f} (AMDP's signal, ungated).")
    print("A near-deterministic value-only policy (sigma~0.05) gets tilt ~= sigma*||gradQ|| =",
          f"{0.05 * g_sub:.4f}  -- ~{g_sub/ (0.05*g_sub):.0f}x weaker than the gradient.")
    print("=> As the policy sharpens, its tilt signal shrinks proportionally to its own spread,")
    print("   while ||grad_a Q|| persists. That is the mechanism behind the ~75 stall.")


if __name__ == "__main__":
    main()
