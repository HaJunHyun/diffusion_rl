# TM-AMDP / TMFlow — gradient-free MaxEnt diffusion RL (DIME additions)

Snapshot of **our** implementation. These files are additions to the DIME codebase
([ALRhub/DIME](https://github.com/ALRhub/DIME)); they are kept here as a clean record on this repo.
To **run** them, drop each file into a clone of DIME at the matching path (the runnable copies live
in `trudi/scratch/DIME/`, which is not committed here).

## What this is
We replace AMDP's adjoint-matching actor (which needs `∇ₐQ`) with a **value-only flow actor learned by
tilt matching**, and the soft value with a **divergence-free entropy surrogate** — i.e. **no derivative
estimators anywhere** (no `∇ₐQ`, no CNF/Hutchinson divergence, no determinant). Built on DIME's
off-policy framework + distributional critic.

## Files (place at these paths inside a DIME clone)
| file | path in DIME | role |
|---|---|---|
| `diffusion/tmflow.py` | `diffusion/tmflow.py` | **core** — `TMFlow`: `update_critic` (surrogate soft-backup), `update_actor` (standard ITM; `pure_doc` mode = documentation-exact), warm-start, setup |
| `diffusion/od/flow_sampling.py` | `diffusion/od/flow_sampling.py` | flow actor + `ode_latents`, `flow_action_entropy` (divergence-free entropy surrogate), `vp_interp`, matched-erf, `two_hot`, `critic_q_min` |
| `diffusion/flow_policy.py` | `diffusion/flow_policy.py` | `FlowVelocityNet`, `matched_constants`, `erf_squash` |
| `configs/alg/tmflow.yaml` | `configs/alg/tmflow.yaml` | TMFlow config |
| `run_tmflow.py` | `run_tmflow.py` | entry point |
| `diag_tilt.py` | `diag_tilt.py` | the σ-gating diagnostic |
| `gen_amdp_pairs.py` | `gen_amdp_pairs.py` | AMDP→flow pairs (warm-start) |
| `diffusion/amdp.py`, `diffusion/od/amdp_sampling.py`, `configs/alg/amdp.yaml`, `run_amdp.py` | same | the gradient-based **AMDP baseline** we ported |
| `tm_flow_ti_trainer.py`, `tm_flow_sac.py` | repo root | earlier standalone (pre-DIME-port) trainers |

## Run
```bash
# from scratch (TMFlow)
python run_tmflow.py alg=tmflow env_name=dm_control/cartpole-swingup seed=0 wandb.activate=false
# documentation-exact mode (no beta-conditioning, iterative refinement)
python run_tmflow.py alg=tmflow ... alg.actor.pure_doc=true
# gradient baseline
python run_amdp.py  alg=amdp  env_name=dm_control/cartpole-swingup seed=0 wandb.activate=false
```

## Key result
The method is correctly implemented and stable, but **caps well below gradient-based AMDP** (e.g. a
stable ~75 on cartpole-swingup vs AMDP's ~842). Cause — the **σ-gating mechanism**: the tilt-matching
improvement signal is `Cov(İ, R | I_t) ≈ σ_policy · ‖∇ₐQ‖`, i.e. the gradient signal *gated by the
policy's own spread*, so it self-extinguishes as the policy sharpens. AMDP uses `‖∇ₐQ‖` ungated.
Confirmed intrinsic by a pure-vs-carryover head-to-head (`diag_tilt.py`). See `../RESEARCH_NOTES.md`
(2026-06-27 section) for the full derivation, experiments, and the divergence-free surrogate.
