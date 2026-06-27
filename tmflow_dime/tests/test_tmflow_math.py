"""Lightweight math/correctness tests for TMFlow. Run from the DIME repo root:

    MUJOCO_GL=egl python tests/test_tmflow_math.py

Covers: matched-erf uniformity, VP beta=0 reference velocity, constant-Q no-op actor update,
no autodiff-divergence in the entropy surrogate, entropy backup constant removal, weighted TR.
Exits non-zero if any check fails.
"""
import math
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # DIME repo root

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from diffusion.flow_policy import FlowVelocityNet, matched_constants, erf_squash
from diffusion.od import flow_sampling as fs
from diffusion.od.flow_sampling import companion_sde_weight, apply_v, flow_action_entropy
import diffusion.tmflow as tm

RESULTS = []
def check(name, cond, detail=""):
    cond = bool(cond)
    RESULTS.append(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")

key = jax.random.PRNGKey(0)
A, OBS = 4, 6
base_std, k = matched_constants(0.1, 2.0)

net = FlowVelocityNet(action_dim=A, hidden=32, n_layers=2)
v = net.init(key, jnp.zeros((2, A)), jnp.zeros((2, OBS)), jnp.zeros((2, 1)), jnp.zeros((2, 1)))
state = TrainState.create(apply_fn=net.apply, params=v["params"],
                          tx=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3)))

# ---- Test 1: matched-erf gives Uniform(-1,1): mean~0, var~1/3, support in [-1,1] ----
key, sk = jax.random.split(key)
a = erf_squash(base_std * jax.random.normal(sk, (200000, A)), k)
check("T1 matched-erf mean~0", abs(float(jnp.mean(a))) < 0.01, f"mean={float(jnp.mean(a)):.4f}")
check("T1 matched-erf var~1/3", abs(float(jnp.var(a)) - 1/3) < 0.01, f"var={float(jnp.var(a)):.4f} (target 0.3333)")
check("T1 matched-erf in [-1,1]", float(jnp.max(jnp.abs(a))) <= 1.0, f"max|a|={float(jnp.max(jnp.abs(a))):.4f}")

# ---- Test 2: VP beta=0 reference velocity is 0 (zeros-init net + exact branch) ----
key, sk = jax.random.split(key)
zt = base_std * jax.random.normal(sk, (64, A))
v0 = apply_v(state, state.params, zt, jnp.zeros((64, OBS)), jax.random.uniform(sk, (64, 1)), jnp.zeros((64, 1)))
check("T2 v(beta=0)~0 (zeros-init)", float(jnp.mean(jnp.abs(v0))) < 1e-6, f"mean|v|={float(jnp.mean(jnp.abs(v0))):.2e}")

# ---- Test 6: weighted-TR == (2/pi)tan(pi t/2); TR/dim with dv=ones equals the weight ----
for tv in [0.1, 0.25, 0.5, 0.75]:
    w = float(companion_sde_weight(jnp.array([[tv]]), 1e-3)[0, 0])
    ref = (2 / math.pi) * math.tan(0.5 * math.pi * tv)
    check(f"T6 weight(t={tv})", abs(w - ref) < 1e-5, f"w={w:.5f} ref={ref:.5f}")
tfix, dv = 0.5, jnp.ones((10, A))
w_tr = companion_sde_weight(jnp.full((10, 1), tfix), 1e-3)[:, 0]
tr_per_dim = float(jnp.mean(w_tr * jnp.sum(dv ** 2, -1)) / A)
check("T6 TR/dim==weight (dv=ones)", abs(tr_per_dim - (2 / math.pi) * math.tan(0.5 * math.pi * tfix)) < 1e-5,
      f"tr/dim={tr_per_dim:.5f}")

# ---- Test 4: no autodiff-divergence ops inside the entropy surrogate ----
ent_src = inspect.getsource(flow_action_entropy)
banned = [b for b in ["jacfwd", "jacrev", "hutchinson", ".jvp(", ".vjp(", "linearize", "jnp.trace", "trace("]
          if b in ent_src]
check("T4 no autodiff/divergence ops in entropy", len(banned) == 0, f"found={banned}")

# ---- Test 5: entropy backup constant removal: at v=0, H_raw=d*log2, H_backup=0; critic uses H_backup ----
key, sk = jax.random.split(key)
_, H = flow_action_entropy(state, state.params, jnp.zeros((64, OBS)), sk, 1.0, A, 8, base_std, k, 0.05)
Hraw = float(jnp.mean(H)); Hbackup = Hraw - A * math.log(2.0)
check("T5 H_raw~d*log2 at v=0", abs(Hraw - A * math.log(2.0)) < 1e-3, f"H_raw={Hraw:.4f} d*log2={A*math.log(2.0):.4f}")
check("T5 H_backup~0 at v=0", abs(Hbackup) < 1e-3, f"H_backup={Hbackup:.4f}")
crit_src = inspect.getsource(tm.TMFlow.update_critic)
check("T5 critic backup uses H_backup", ("H_backup = H_next" in crit_src) and ("alpha * H_backup" in crit_src), "")
check("T5 critic logs raw + backup", ("entropy_next_raw" in crit_src) and ("entropy_next_backup" in crit_src), "")

# ---- Test 3: constant-Q => Rbar=0, coef=1, T=v_src => actor update is a no-op ----
fs.setup_constants(A, 8, 0.1, 2.0, n_beta_act=3, k_act=2, center_reward=True, itm_exact=True,
                   tilt_clip=5.0, use_velocity_tr=True, vtr_lambda=1.0, b0_coef=1.0, ent_eps=0.05,
                   pure_doc=False, pure_h=0.2, interpolant="vp", det_z0=False)
tm.critic_q_min = lambda qf, p, bs, obs, act, z, dk: jnp.full((obs.shape[0],), 7.0)  # constant Q

class _D:  # minimal stand-ins; mocked critic ignores their contents
    pass
qf = _D(); qf.params = {}; qf.batch_stats = {}
ec = _D(); ec.params = {}; ec.apply_fn = lambda d, n: jnp.array(5.0)
astate = TrainState.create(apply_fn=net.apply, params=v["params"],
                           tx=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3)))
before = jax.tree_util.tree_leaves(astate.params)
key, sk = jax.random.split(key)
with jax.disable_jit():  # run eagerly so the minimal dummy qf/ec stand-ins are not traced as arrays
    new_state, *_ = tm.TMFlow.update_actor(astate, qf, ec, jnp.zeros((4, OBS)), jnp.array(0.0),
                                           sk, jnp.linspace(-10, 10, 11), None, None)
after = jax.tree_util.tree_leaves(new_state.params)
moved = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(after, before))
check("T3 constant-Q no-op actor update", moved < 1e-4, f"max|dparam|={moved:.2e}")

n_fail = sum(1 for r in RESULTS if not r)
print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed; {n_fail} failed.")
import sys; sys.exit(1 if n_fail else 0)
