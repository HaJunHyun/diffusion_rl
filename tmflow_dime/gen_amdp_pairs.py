"""Generate (state, action) pairs from a trained AMDP actor checkpoint, for warm-starting the
TMFlow flow actor by CFM distillation. Reuses run_amdp._create_alg to build the AMDP model (so
the obs handling / score-net / amdp_sample match exactly), loads the checkpoint, rolls out, saves.

Run e.g.:
  python gen_amdp_pairs.py alg=amdp env_name=dm_control/dog-run seed=0 wandb.activate=false \
    +amdp_ckpt=outputs/amdp_ckpt_seed0/ckpt +amdp_ckpt_step=600000 +n_pairs=50000 \
    +pairs_out=amdp_dogrun_pairs.npz hydra.run.dir=outputs/gen_pairs hydra.job.chdir=False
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
    ckpt = cfg.get("amdp_ckpt", "outputs/amdp_ckpt_seed0/ckpt")
    nstep = int(cfg.get("amdp_ckpt_step", 600000))
    model.load_model(ckpt, nstep, nstep)
    print(f"loaded AMDP checkpoint {ckpt} @ {nstep}")

    env = gym.make(cfg.env_name)
    keys = list(env.observation_space.keys()) if isinstance(env.observation_space, gym.spaces.Dict) else None
    n_pairs = int(cfg.get("n_pairs", 50000))
    key = jax.random.PRNGKey(int(cfg.seed))

    S, A, rets = [], [], []
    obs, _ = env.reset(seed=int(cfg.seed)); ep = 0.0
    while len(S) < n_pairs:
        flat = flatten_obs(obs, keys)
        key, sk = jax.random.split(key)
        act, *_ = DiffPol.sample_action(
            model.policy.actor_state, model.policy.actor_state.params,
            jnp.asarray(flat[None]), sk, model.policy.sampler)
        act = np.asarray(act[0])
        S.append(flat); A.append(act)
        obs, r, term, trunc, _ = env.step(np.clip(act, -1.0, 1.0)); ep += float(r)
        if term or trunc:
            rets.append(ep); ep = 0.0; obs, _ = env.reset()

    out = cfg.get("pairs_out", "amdp_pairs.npz")
    S = np.asarray(S, np.float32); A = np.asarray(A, np.float32)
    np.savez(out, states=S, actions=A)
    print(f"saved {S.shape[0]} pairs (obs_dim={S.shape[1]}, act_dim={A.shape[1]}) -> {out}")
    print(f"AMDP rollout return: mean={np.mean(rets) if rets else float('nan'):.1f} "
          f"over {len(rets)} eps (action range [{A.min():.2f},{A.max():.2f}])")


if __name__ == "__main__":
    main()
