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
| `tests/test_tmflow_math.py` | `tests/test_tmflow_math.py` | math/correctness checks (matched-erf, VP β=0, constant-Q no-op, no-divergence, entropy-constant, weighted TR) |
| `tm_flow_ti_trainer.py`, `tm_flow_sac.py` | repo root | earlier standalone (pre-DIME-port) trainers |

## Run
```bash
# from scratch (TMFlow)
python run_tmflow.py alg=tmflow env_name=dm_control/cartpole-swingup seed=0 wandb.activate=false
# mirror-descent diagnostic (single non-conditioned net; NOT the exact beta path -- see comments)
python run_tmflow.py alg=tmflow ... alg.actor.pure_doc=true
# gradient baseline
python run_amdp.py  alg=amdp  env_name=dm_control/cartpole-swingup seed=0 wandb.activate=false
# math/correctness tests
python tests/test_tmflow_math.py
```

## Formulation fixes (math-correctness pass)
The implementation was aligned to the TM-AMDP formulation: (1) VP stochastic interpolant; (2) **exact**
Gaussian reference at β=0 (`y∼ρ_ref`, `v_{t,0}=0`, not approximated by the net); (3) ITM actor with scalar
`R=Q/α`; (4) divergence-free **companion-SDE** entropy surrogate `H_lb=d·log2−∫(2/σ_t²)‖b‖²dt`;
(5) **AMDP/SOC-aligned weighted velocity TR** `(2/σ_t²)‖b−b_old‖²` (the *same* `2/σ_t²` weight as the
entropy; on by default); (6) the `d·log2` constant is dropped from the **critic backup** (`H_backup=−energy`)
to avoid atom saturation, while raw entropy is still logged + used by the α-dual. No `∇ₐQ`, no CNF
divergence, no Hutchinson trace, no tanh squashing.

## Key result
The method is correctly implemented and stable, but **caps well below gradient-based AMDP** (e.g. a
stable ~75 on cartpole-swingup vs AMDP's ~842). Cause — the **σ-gating mechanism**: the tilt-matching
improvement signal is `Cov(İ, R | I_t) ≈ σ_policy · ‖∇ₐQ‖`, i.e. the gradient signal *gated by the
policy's own spread*, so it self-extinguishes as the policy sharpens. AMDP uses `‖∇ₐQ‖` ungated.
Confirmed intrinsic by a pure-vs-carryover head-to-head (`diag_tilt.py`). See `../RESEARCH_NOTES.md`
(2026-06-27 section) for the full derivation, experiments, and the divergence-free surrogate.
