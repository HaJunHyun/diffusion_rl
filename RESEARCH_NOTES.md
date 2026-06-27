# TruDi Reproduction — Research Notes / Progress Log

Goal: reproduce **TruDi** ("Trust-Region Diffusion Policies for Massively Parallel On-Policy
RL", Le et al., ICML 2026, **arXiv 2606.15260**) — *exactly like the paper*. No official TruDi
code exists, so we build on **REPPO** (Voelcker et al. 2025, `github.com/cvoelcker/reppo`,
which TruDi extends) and use **DIME** (Celik et al. 2025, `github.com/ALRhub/DIME`, which TruDi
cites for the diffusion entropy bound) as the reference for the MaxEnt machinery.

Code lives in `trudi/` (fork of REPPO). Conda env `trudi` (Python 3.12). All runs on shared
8×RTX-3090 (driver 570 / CUDA 12.8). Reproduction plan: `REPRODUCTION_PLAN.md`. Paper analysis:
`paper_notes/`.

---

## Timeline / phases

- **Phase 0** — stand up REPPO, validate the sim+algo+eval stack on the box.
- **Phase 1** — implement + unit-test the diffusion actor (the architectural delta).
- **Phase 2 v1** — diffusion actor in the REPPO loop + the **trajectory-KL trust region** (TruDi's core).
- **Phase 2 v2** — **MaxEnt**: ELBO entropy lower bound, entropy-augmented soft-Q, α temperature dual.

---

## Key diagnoses (the hard-won lessons)

### D1. Trajectory-KL: handle the deterministic last step
Posterior variance → 0 at `n=1` (deterministic step) ⇒ per-step KL ill-defined. **Fix:** skip
`n=1` in the KL sum + floor variances. KL estimator then well-behaved (0 for identical policies,
finite & >0 otherwise, gradients flow).

### D2. Trajectory-KL **scale ≠ paper's ε**
Our trajectory-KL magnitude is **~7–25 per update** (max ~115); the paper's trust-region
threshold is **ε = 0.1**. ⇒ our estimator's *units differ* from the paper (variance flooring,
analytic-per-step vs sampled-log-ratio, excluded last step). `kl_bound` is therefore **not yet
comparable to ε**; reconciling requires matching the paper's exact `c(s)` log-ratio form + kernel
variances. **RESOLVED (E8)** — the VP-SDE/Euler–Maruyama rewrite (`diffusion_actor_sde.py`) put the actor in the paper's OU units, so the trajectory-KL ≈ 0.15–0.30 and **ε=0.1 is now meaningful**.

### D3. Fixed-α MaxEnt over-regularizes ⇒ the paper auto-tunes α
With a **fixed** α=0.05, the entropy term `−γα·logπ` dominated CheetahRun's small early reward:
return stuck at **~11** (vs **237** without entropy), value never grew (~0.4). This is exactly
why TruDi/SAC/DIME **auto-tune α via a dual**. → motivated the α-dual run (in progress).

### D4. Entropy sign convention (verified against DIME)
Our `sample_and_logprob` returns the **ELBO ≈ log π** (call it `logp`). Then: entropy `H ≈ −logp`;
soft reward `= r − γα·logπ(a′)` (= `r + γα·H`); in-region actor loss `= α·logπ − value`
(= maximize `value + α·H`). Matches DIME's `od_sampling.py` / `dime.py` forms.

---

## Components implemented (files)

- `src/networks/diffusion_actor.py` — **DiffusionActor**: VP cosine schedule (β-clipped),
  N=8, ResMLP 3×512 + GeLU + LayerNorm + Fourier time-embed (dim 32), ε-prediction.
  - `sample` / `det_action` — reverse-SDE (train) / probability-flow ODE (eval).
  - `bc_loss` — denoising loss (used by the toy test).
  - `trajectory_kl(obs, old_eps_fn, key, K)` — TruDi trust-region surrogate (Phase 2 v1).
  - `sample_and_logprob(obs, key)` — action + **trajectory-ELBO log π** (Phase 2 v2 / MaxEnt).
- `src/jaxrl/trudi.py` — fork of `reppo.py`: diffusion actor in the loop; pathwise gradient
  through the chain; trajectory-KL split-clipped loss + dual-λ; MaxEnt soft reward +
  in-region `α·logπ − value` + α temperature dual. HL-Gauss distributional critic + TD(λ) kept
  from REPPO.
- `config/trudi.yaml` — config (paper hyperparameters pinned where known).
- `scratch/toy_diffusion_bc.py`, `scratch/test_trajectory_kl.py` — unit tests/gates.
- `scratch/DIME/` — cloned reference (entropy LB / soft-Q / kernels).

---

## Experiments (all CheetahRun unless noted; MJX/MuJoCo-Playground; small_data override; 1 seed)

| # | Run | Setting | Steps | Result | Takeaway |
|---|---|---|---|---|---|
| E0 | Toy multimodal BC (gate) | 8-Gaussian ring, N=8 | — | SDE **8/8 modes**, 2.98/3 bits; ODE on-ring | diffusion actor + both samplers correct |
| E1 | `trajectory_kl` unit test | identical vs different actors | — | KL 0 / finite>0; grad-norm 2.5e4 | trust-region estimator correct & differentiable |
| E2 | `sample_and_logprob` unit test | random actor | — | logp finite; grad-norm 28.5 | ELBO entropy estimate correct & differentiable |
| E3 | **REPPO baseline** (Gaussian) | published REPPO | 3M | return **56 → 677** (~3.8 min); published ~933 @50M | Phase 0 stack validated; wandb→user entity works |
| E4 | **TruDi v1** trust region OFF | `kl_bound=50` | 1M | return **9 → 237**; mean KL ~25 | diffusion pathwise DPG learns; KL scale measured |
| E5 | **TruDi v1** trust region ON | `kl_bound=10` | 1M | return **7 → 99**; mean KL **25 → 7** | **trust region demonstrably throttles policy step**; tighter⇒slower (expected) |
| E6 | **MaxEnt** fixed α | `α=0.05`, dual off | 1M | return **6 → 11**; value stuck ~0.4 | **over-regularized** (D3) → motivates α-dual |
| E7 | **MaxEnt** α-dual ON (DDPM) | `ent_start=0.01, ent_target=6` | 1M | return **6 → 173**; α auto **0.010→0.004**; value 0.37→11.6 | **dual recovers learning** (confirms D3); MaxEnt v2 validated |
| E8 | **TruDi-SDE** (exact VP-SDE/EM, both mech.) | ε=0.1, α-dual, K=2 | 1M | return **4 → 517**; **KL ~0.15–0.30 (≈ε)**; λ 0.010→0.030; value→25 | **exact formulation works**; beats DDPM (173–237) & REPPO@1M (~497); **ε now meaningful** |
| E9 | **TruDi-SDE** 50M metric run | full DMC config, 4 seeds, ε=0.1 | 50M | *in progress* (`bn22mcrdd`) | regenerate paper's metric (IQM±CI) vs REPPO ~933 |
| E10 | **AMDP** (reciprocal adjoint matching) — *2nd method* | fixed α=0.1, ε=1.0, N=16 | 1M | return **2 → 338**; ent_lb **0.69(=log2)→−0.07**; q→15.3; ‖∇Q‖→0.30 | **AMDP implemented & learns**; AM-on-moving-soft-Q works; all diagnostics sane |

Reference points: REPPO Gaussian ≈ **497 @1M**, **933 @50M** (CheetahRun, 40 seeds, published CSV).

**Reading:** the *mechanisms* work (E1–E6 all run & behave as designed). On CheetahRun (≈unimodal,
easy) TruDi v1 underperforms the Gaussian baseline — expected: no benefit from multimodality
here, untuned, only 2 KL chains, short budget. TruDi's advantage is on hard/multimodal tasks
(paper's claim), which we have not yet tested.

---

## Fidelity audit vs paper (status)

**Done / faithful:** diffusion actor architecture (VP cosine, N=8, ResMLP+GeLU+LN+Fourier32,
ε-pred) · pathwise gradient through the denoising chain · trajectory-KL trust region + dual-λ ·
HL-Gauss distributional critic + TD(λ) · ELBO entropy lower bound · entropy-augmented soft-Q ·
in-region `α·logπ − Q` actor loss · α temperature dual · probability-flow ODE eval.

**Pending / not-yet-exact:**
1. **α-dual calibration** — `ent_target` is on our ELBO log-π scale (≈2–4), which differs from
   DIME's (16-step, init_std 2.5); needs tuning (E7 is the first attempt).
2. ~~**KL-scale ↔ ε=0.1**~~ **DONE** — actor rewritten to the exact VP-SDE/Euler–Maruyama (DIS)
   formulation (`diffusion_actor_sde.py`); trajectory-KL now lands at ε=0.1 (E8).
3. ~~**Kernel parameterization (DDPM vs VP-SDE)**~~ **DONE** — now the paper's continuous **VP-SDE/OU**
   discretized by Euler–Maruyama (DIS), matching DIME exactly; `DiffusionActorSDE` is the actor used.
4. **Eval protocol** — only CheetahRun, 1 seed, ≤1M steps. Paper: **73 tasks / 4 sims / 10 seeds**,
   IQM+95% bootstrap CIs, **Behavior-Entropy** multimodality, matched-wall-clock, ablations
   (T, ε, ODE/SDE/best-of-K).
5. **Unpinned hyperparameters** — K (KL chains), target entropy ε_H̄, dual LRs not stated in the
   paper; using sensible guesses.

**Meta-caveat:** no official TruDi code; entropy machinery follows **DIME** (cited by TruDi). The
arXiv equations are verified (2606.15260, LaTeX source), but a couple of appendix sign/detail
points were internally inconsistent — resolved to the mathematically-consistent MaxEnt form.

---

## Sources of truth
- **TruDi** arXiv **2606.15260** — exact equations transcribed from the LaTeX-HTML.
  Key: trajectory-KL trust region (Eq. 14), split loss `h`/`g` (Eq. 181–182), entropy LB (Eq. 117),
  augmented Q (Eq. 118), duals (Eq. 183–184), PF-ODE eval w/ score scaling (Eq. 185–187;
  **c=1/2 is marginal-matching, c=1.0 is a sharpening heuristic**).
- Pinned hyperparameters (Tables 3–5): N=8; cosine β∈[1e-4, 2e-2]; **ε=0.1**; minibatch 2048,
  epochs 8, Adam 3e-4; time-embed 32; per-suite critic ranges (DMC [0,150], Humanoid ±10,
  ManiSkill ±15, HumanoidBench ±250), γ 0.99/0.97.
- **DIME** (`ALRhub/DIME`, JAX) — reference for the path-ELBO entropy (`od_sampling.py`),
  soft-Q target + actor loss + α dual (`dime.py`). Target entropy hard-coded `action_dim×4`.

---

## Next steps
1. Land E7 (α-dual): confirm α auto-decreases, return recovers toward ~200+, entropy calibrated.
2. Reconcile `c(s)` to the paper's log-ratio form → set `ε=0.1` meaningfully → run with both
   MaxEnt + trust region active.
3. Move to a **multimodal task** (PushT / StackCube) for a TruDi-vs-REPPO head-to-head with the
   Behavior-Entropy metric (where diffusion should actually win).
4. Scale eval (more tasks/seeds, IQM-CIs) + ablations (T, ε, ODE-vs-SDE).

---

## AMDP-paper reproductions (Thilges et al., *Scalable MaxEnt RL via Adjoint Matching*)

Two figures from the AMDP paper, using the two methods we built.

### Table 1 — Runtime of one training iteration (the "simulation-free" claim)
**Claim:** AMDP's *update* cost is invariant to the number of diffusion steps (the adjoint-matching
objective is simulation-free / backprop-free), whereas reverse-KL / pathwise (= backprop through the
denoising chain) blows up with steps. We measured per-iteration wall-clock on **CheetahRun (MJX)**,
splitting **Env.** (rollout = `collect_rollout`) and **Upd.** (training = `learn_step`), with all
methods on an identical update budget (num_envs 1024, num_steps 128, num_mini_batches 64, num_epochs 4
⇒ 256 grad steps/iter), single RTX-3090 (24 GB). Harness: `trudi/scratch/bench_table1.py`
(exposes each loop's `collect_rollout`/`learn_step` via a non-breaking `train_fn._bench`).

| Method | Diff. steps | Env. rollout (ms) | Upd. training (ms) |
|---|---:|---:|---:|
| REPPO (Gaussian) | – | 75 | 760 |
| **AMDP** (adjoint matching) | 16 | 1 544 | **1 247** |
| **AMDP** | 128 | 12 083 | **1 253** ← flat |
| **TruDi** (backprop-through-chain) | 16 | 1 540 | **42 886** |
| **TruDi** | 128 | ~12 000 | **OOM** (needed ~33 GB > 24 GB) |

**Result:** claim reproduced. AMDP `Upd.` is flat across an 8× step increase (1247→1253 ms, +0.5%);
TruDi `Upd.` is **34× costlier already at N=16** and at N=128 the backprop graph **doesn't fit in
24 GB** — the memory blow-up is itself the scalability point. Both methods' `Env.` (rollout) grows
~linearly with steps (same SDE simulation). (Paper: AMDP 994→991 flat; rev-KL 9944→71659.)

### AMDP trust region — implemented (answer to "did we do the TR update?")
Yes. `trudi/src/jaxrl/amdp.py` implements the paper's **L2-on-drift** trust region (Eq. 18):
`tr_l2 = ½‖u_θ − u_old‖²` added to the actor loss with a dual λ (`amdp.py:543`), dual ascent toward
ε=`kl_bound` (`amdp.py:545-557`), `update_kl_lagrangian: true` by default. It was **ON** in the 50M
CheetahRun comparison run (`kl_bound=1.0`), alongside the α temperature dual.

### Figure 3 — Off-policy AMDP vs DIME (dog-run), *in progress*
Fig 3 is **off-policy** (replay buffer) on DMC dog/humanoid (CPU `dm_control`), comparing AMDP to
**DIME** (Celik et al.). Our on-policy REPPO stack can't produce it, so we reproduce it the way the
paper does — an **objective swap inside DIME's own off-policy loop**:
- DIME repo cloned + its `dime` conda env built (py3.11, jax 0.4.33, flax 0.9.0 linen, dm_control 1.0.14).
- DIME's published `paper_results/dmc_dog_run` (10 seeds → 3M) used directly for the **DIME** line (no re-run).
- **AMDP line** = `diffusion/amdp.py::AMDP(DIME)` — a thin subclass reusing DIME's replay buffer,
  distributional CrossQ critic, soft-Bellman, α-dual, env, eval **unchanged**; only the actor is swapped:
  `diffusion/od/amdp_sampling.py` (Dirac-prior controlled SDE, geometric σ, erf squash, `running_costs=−L_ENT`)
  + `update_actor` doing the adjoint-matching regression (drift → σ(1/α)∇_{X₁}Q at reciprocal-bridge points,
  ∇ₐQ from the distributional critic). Sign trick: `target_entropy = −amdp_target` so DIME's α-dual is reused.
- Validated: AMDP actor unit tests pass (L_ENT=log2 at init, action∈(−1,1), finite grads through u_θ only);
  stock DIME smoke on dog-run OK; AMDP smoke caught + fixed a cost-shape bug ([batch]→[batch,1]).
- MVP scope (user-chosen): dog-run, 3 AMDP seeds, plot via `scratch/DIME/plot_fig3.py` (IQM±95% CI).

---

## CURRENT METHOD (new research direction): Gradient-free MaxEnt diffusion RL via Tilt Matching ("TM-AMDP")

Full write-up: `paper_notes/proposal.md`. This section is the running log of the method + the
hard-won findings. **One-line:** keep AMDP's MaxEnt RL but make the actor a **deterministic flow**
trained by **value-only Tilt Matching**, and get the soft value from **thermodynamic integration** —
so the algorithm uses **no derivative estimator at all** (no `∇ₐQ`, no density determinant). "AMDP
minus every derivative."

### The resolved algorithm (frozen design)
- **Actor:** β-conditioned flow `v_θ(z,s,t,β)`; `Z_0∼N(0,σ_0²)`, ODE to `Z_1`, `a=erf(kZ_1)`.
  Updated by value-only tilt matching: covariance/ITM target `y=v_β+δβ·R_c·(İ_t−v_β)`, potential
  `R=Q/α`, β-swept `0→1`. **No `∇ₐQ`, no chain backprop.**
- **Critic:** distributional categorical (DIME's representation). Target = **TI soft value**
  `V(s')=∫₀¹E_{ρ_β}[Q(s',·)]dβ` (value-only; samples `ρ_β` from the β-conditioned flow), projected
  **two-hot** onto the atoms, cross-entropy loss. **No divergence/determinant.**
- **Trust region (the AMDP TR, transported):** `½‖u−u_old‖²` is AMDP's *Girsanov path-KL*; the flow
  analog is the **`w_t`-weighted velocity-L2** `E_{t,I_t}[w_t·½‖v_θ−v_old‖²]`, `w_t=2t/(1−t)` (linear
  interpolant) = `KL(π_new‖π_old)` of the flow's natural SDE realization. Dual `λ`, **capped**.
- **Supporting:** matched-erf (`σ_0=σ̄₁`, `k=1/(√2σ_0)` ⇒ β=0 = uniform, log-vol const = `d log2`);
  `β=0` boundary loss (`v=c(t)z`, also a stabilizer); `Z_0`-only stochasticity; actor grad-clip.

### Why β-conditioning + TI (the derivative-free resolution)
There are two ways to get the MaxEnt soft value for a flow: (i) the flow's exact `log π` via the CNF
divergence — but that needs a **Hutchinson trace `∇·v`, a derivative estimator** (merely trades the
actor's `∇ₐQ` for a critic-side `∇·v`), and it was **empirically unstable** (log-π boundary feedback
→ divergence); (ii) **thermodynamic integration** — value-only, derivative-free, empirically clean.
We take (ii). Consequence: TI must *sample* `ρ_β` at a β-grid ⇒ the **β-conditioned net is required**
(Tilt-Matching's own sampler is β-free, but it never needs the free energy; RL does). So "drop β"
(β-free + CNF) and "no derivative" are mutually exclusive — we chose derivative-free.

### Journey / findings (the debugging arc, standalone `scratch/DIME/tm_flow_ti_trainer.py`)
- **Gates (Phase 0 / issue-B / Phase 1) passed:** value-only TM flow reaches a Boltzmann target;
  `∇ₐQ`-vs-value robustness (value target flat under critic roughness, gradient target ~linear); TI
  accurate to `d=38` with ≥17 β-points; β-conditioned flow + matched-erf + β=0 boundary + CFM distill.
- **Stabilization (cartpole-balance):** the **trust region is load-bearing** (TR off → velocity
  diverges → collapse, = AMDP's "no KL bound" failure); **actor grad-clip** needed (unclipped → 1e9
  spikes); **cap λ** (≤20, not 1e4) so the dual damps without freezing; the **`w_t`-weighted** TR
  (derived as the Girsanov path-KL) beats the unweighted `w≡1` (which over/under-constrains).
- **TI vs CNF:** first wrongly preferred the CNF density (it needs Hutchinson); reversed to TI under
  the no-derivative principle. TI critic empirically **far cleaner** (loss `<1` vs hundreds, no
  log-π blow-ups).
- **Distributional-critic port (stage 1) found TWO real bugs the scalar critic had hidden:**
  1. **Inflation-constant atom saturation.** The `αd log2` log-volume term in the TI value is
     *state-independent* but **accumulates** `≈αd log2/(1−γ) ≈ 345` over the bootstrap → exceeds the
     categorical `v_max` → every target pins to the top atom → critic goes constant → frozen. **Fix:
     drop the `αd log2` constant in the bootstrap** (it's a policy-irrelevant `Q`-shift; the backup
     becomes the standard soft-max / LogMeanExp). *(Proposal §4.4/§5 must reflect this.)*
  2. **Under-sampled tilt signal.** One action per state + batch-mean baseline ⇒ the actor only sees
     cross-*state* `Q` variation, not the cross-*action* advantage. **Fix: K actions per state, **
     **per-state baseline** ⇒ `R_c=A(s,a)=(Q−V(s))/α`.
- **THE KEY FINDING — value-only is exploration-limited, and the toy vehicle is confounded.** On a
  discriminating task (cartpole-**swingup**), even after both fixes, the per-state advantage stayed
  `adv≈0.01 and decreasing` → no tilt signal → return stuck ~170. Diagnosis: a **broad** policy on a
  hard-exploration task never *samples* discriminating actions ⇒ `Q(s,a)≈V(s)` ⇒ value-only has
  nothing to reweight. `∇ₐQ` (which we removed) gives a *directional* signal into unsampled regions;
  value-only can only reweight what it samples. **Critically, a pathwise (gradient) warm-start in the
  same toy ALSO stalled** (~75→~150) ⇒ the **standalone vehicle** (minimal categorical critic + weak
  exploration + 50k steps) is too weak/slow for swingup *regardless of actor*, so it **cannot cleanly
  test actor viability**. DIME/AMDP solve these tasks via CrossQ + tuned exploration + ~300k steps.

### Pivot (current) → the DIME/CrossQ port + the AMDP-distillation warm-start
The value-only actor's viability + the warm-start bet can only be answered in the **validated DIME
harness** (where AMDP provably learns swingup/dog-run). So: port the frozen design into DIME (reuse
its distributional CrossQ critic + replay + env + eval; swap the actor to the flow + tilt-matching;
swap the critic *target* to TI two-hot). **Warm-start** = distill the trained **AMDP actor** (the
checkpointed dog-run seed, GPU 0; `outputs/amdp_ckpt_seed0/ckpt/`) into the flow, *then* value-only
fine-tune — a good init puts the policy near discriminating actions so `adv>0`. This reframes the
contribution honestly as **"distill once, then robust gradient-free fine-tuning"** (offline→online),
not "from-scratch value-only" (which the exploration limit makes dubious on hard tasks).

### Files (current method)
- `scratch/DIME/tm_flow_ti_trainer.py` — standalone derivative-free trainer (β-cond flow + TI critic
  + value-only per-state-advantage tilt + `w_t`-TR + distributional categorical critic + pathwise
  warm-start option). The de-risking vehicle; found the bugs above.
- `scratch/DIME/tm_flow_sac.py` — β-free variant (rejected: needs CNF `log π` = a derivative, unstable).
- `scratch/DIME/diffusion/flow_policy.py` — `FlowVelocityNet`, matched-erf, ode_sample, CFM-distill,
  β=0 boundary (Phase-1 validated).
- `paper_notes/proposal.md` — the full proposal.
- **In progress:** `scratch/DIME/diffusion/tmflow.py` (+ `run_tmflow.py`, `configs/alg/tmflow.yaml`) —
  the DIME port (this section's pivot).

### Next steps
1. **DIME port** (tmflow.py): flow actor in DIME's policy + `update_actor` (value-only per-state-adv
   tilt + `w_t`-TR) + `update_critic` (TI two-hot target, drop the log-vol constant). Smoke on a DMC task.
2. **Warm-start**: distill the AMDP dog-run checkpoint → flow; value-only fine-tune; check `adv>0`.
3. **Head-to-head**: AMDP vs AMDP-minus-∇ₐQ (ours) on dog-run + a **critic-noise robustness** study
   (the core pitch: value-only is robust to critic roughness where `∇ₐQ` is not).

### Port + warm-start status (overnight session 06-27)
- **DIME/CrossQ port WORKS.** `diffusion/tmflow.py` (TMFlow(DIME)) + `diffusion/od/flow_sampling.py` +
  `configs/alg/tmflow.yaml` + `run_tmflow.py`. Runs end-to-end on **cartpole AND dog-run (d=38)**.
  Bugs fixed: `float(beta)` tracer; and the **10-stage unrolled actor loop blew up the d=38 XLA
  compile → both beta-loops converted to `jax.lax.scan`** (compile once). Heavy per-step cost (TI
  scan + actor scan) ⇒ keep settings light on dog (diff_steps 4-8, n_beta 5, k_act 4, utd 1) and run
  one at a time (two dog runs contend for CPU).
- **AMDP 1M baseline = 677** (`outputs/amdp_ckpt_seed0/ckpt/actor_state_1000000.msgpack`); 50k
  (state,action) distillation pairs saved (`amdp_dogrun_pairs.npz`, rollout return 677).
- **BLOCKER — warm-start distillation does not preserve performance.** CFM-distilling the d=38 AMDP
  policy into the flow: distill loss falls (37→11 with bigger net 512x4 / 50k steps / lr 1e-3) but the
  **post-distill eval stays ~28-102 (vs 677), and LOWER loss gave WORSE eval** (102 at 15k → 28 at 50k).
  ⇒ the CFM (conditional-mean velocity) objective is **mode-averaging / misaligned with return**; dog's
  near-saturated actions (`inv_erf(±0.999)≈±2.7`) + sensitive control punish the residual. The fine-tune
  then degrades the weak init (45→5) and a NaN control crashed dog physics (now `nan_to_num`-guarded).
- **Open problem (needs direction):** faithfully cloning a high-d diffusion-RL policy into the flow.
  - **(b) deterministic eval (Z_0=0) — TESTED & REJECTED:** det eval = **56.7** (not 677), ≈ the
    stochastic eval. So it's NOT an eval-mode artifact — the CFM distillation genuinely fails to
    reproduce the AMDP action distribution (latent-CFM loss floors ~11 ⇒ distribution mismatch).
  - Remaining candidates: (a) **action-space BC through the ODE** (pathwise) instead of latent CFM;
    (c) validate the warm-start *mechanism* on a **smaller** discriminating task; (d) more data / capacity.
  - **(c) RESULT — 1-D distillation is FAITHFUL.** AMDP-swingup teacher = **842**; CFM-distilling it into
    the flow (15k steps) gives **post-distill deterministic eval = 808 ≈ 842**. ⇒ the warm-start
    distillation **works in low-d**; the d=38 failure is **dimensionality-specific** (high-d CFM clone),
    not a flaw in the warm-start idea. (Also: the eval must be **deterministic, Z_0=0** — stochastic eval
    understates; added `det_z0` to flow_sample.) Fine-tune result below.
  - **(c) FINE-TUNE — temperature mismatch, NOT instability.** From the 808 init, value-only fine-tune
    falls and **stably converges to ~75** (74-78 the whole run). Warming the **critic too** (AMDP ckpt)
    only *delayed* it (6k: 300 vs actor-only 96) — same ~75 endpoint. So not critic-warmup / not a crash:
    the actor **correctly optimizes toward `e^{Q/α=5}`, whose MaxEnt optimum (~75, soft/stochastic) is far
    below the sharp teacher (808)** ⇒ a fixed **α=5 is too soft**; a sharp teacher gets pulled DOWN to the
    soft optimum. **Fix = α handling (auto-tune like AMDP / match teacher α).** Caveat: Q-scale (~tens)
    caps how low α can go before `e^{Q/α}` over-sharpens.
  - **NET (c):** 1-D distillation faithful ✓; value-only fine-tune stable ✓; **the MaxEnt temperature α is
    the lever** that decides hold-vs-soften — likely why the approach looked weak (we ran fixed α
    throughout). **[SUPERSEDED — the α-lever hypothesis was tested and REJECTED, see below.]**
  - **NET (c) FINAL (auto-α + α=1 both tested):** value-only fine-tune converges to **~75 regardless of
    temperature** — α=5, α=1, AND auto-α all give the *same* ~74.5±0.5 attractor (critic warm-start only
    delays it). **α is NOT the lever**; the ~75 attractor is temperature-independent ⇒ a fundamental
    property of the value-only tilt update — it cannot reach/hold the sharp 808 teacher. So reproducible
    it may be a degenerate fixed-point / bug in the advantage-tilt vs an intrinsic limit (needs per-step
    adv-magnitude / policy-spread diagnostics to distinguish). **CORE OBSTACLE = value-only fine-tune
    does not maintain a good sharp policy — not exploration, not α.** This is the central open problem
    for the gradient-free direction.
- **From-scratch dog-run baseline = ~4 flat over 200k** (no learning) — confirms value-only is
  exploration-limited on d=38, i.e. the warm-start is genuinely needed. **The port itself is done and
  validated; the warm-start is blocked on the distillation above.**

### 2026-06-27 — Document-exact rewrite (divergence-free surrogate) + the σ-gating diagnosis

**Rewrite to match the two pasted documents exactly.** Actor → STANDARD ITM: VP interpolant
(`α=cos(πt/2), β=sin(πt/2)` ⇒ `α²+β²≡1` ⇒ reference velocity `v_ref=0`, so the β=0 boundary is the
trivial `v(β=0)=0` anchor, NOT the linear interpolant's `c(t)z`); exact `T=v_src+(e^{hR̄}−1)(İ−sg[v̂])`;
per-state centering CV; iterative refinement (source = current sg params). Critic/entropy →
**divergence-free companion-SDE surrogate** `H_lb^flow = d·log2 − E_flow[∫(2/σ_t²)‖b_θ‖²dt]`,
`σ_t²=π·cot(πt/2)` (VP), estimated along the flow's own ODE — no Hutchinson divergence, no TI β-grid.
Verified the surrogate math (companion-SDE marginal = flow marginal ⇒ valid entropy LB + ODE-estimable;
`σ_t²/2=(β̇/β)α²−α̇α`). Dropped TI, cv_c, linear interpolant. Files: diffusion/tmflow.py,
diffusion/od/flow_sampling.py (`flow_action_entropy`), configs/alg/tmflow.yaml.

- **Surrogate numerical instability:** with `b0_coef=0` the flow velocity grows unbounded ⇒ energy→1e26
  ⇒ H→−1e26 ⇒ critic pins at −200 (atoms saturate). **The v(β=0)=0 anchor is load-bearing** (opposite of
  my hypothesis that it suppressed velocity growth).
- **Warm-start (811 distill) → collapses to 0** under standard-ITM+surrogate: small-tilt `T≈v_src` +
  iterative source from β=0 + anchor propagate `v→0`. A *separate*, warm-start-specific instability.
- **From scratch: noisy NON-CONVERGENCE, not a clean ceiling.** Default (b0=1) plateaus at ~75 early
  (~120k) then wanders **56–243 (last-10 mean 152±58, peak 243)** through 200k, never locking in — vs AMDP
  **842** (~3–5× below). ⇒ value-only **learns but cannot converge to a sharp policy** (weak σ-gated signal
  → noisy wandering). (Twice I called ~75 a "ceiling"/"plateau-then-climb" prematurely; the data corrected
  both. Lesson: let runs play out before concluding.)
- **WHY the tilt is weak — the σ-GATING MECHANISM (paper-ready answer).** Measured on the real AMDP
  swingup critic (`diag_tilt.py`): value-only's improvement signal is the Q-spread over the policy's OWN
  samples, and to first order **`tilt(σ)=Std_{a'~π}[Q] ≈ σ_policy·‖∇_a Q‖`** — confirmed, ratio 0.77–0.97
  across σ∈[0.02,0.8]. So the tilt is the gradient signal **gated by the policy's own spread**: a sharp
  policy (σ≈0.05) gets a signal ~20× weaker than `‖∇_a Q‖`, shrinking further as it sharpens
  (self-starving). AMDP uses `‖∇_a Q‖` **ungated** — that is the difference, and the slowness.
  - **Context:** the swingup critic is nearly **action-flat** (Q-range 0.435 over a∈[−1,1] on Q~73 ≈ 0.6%;
    argmax 0.29 off the teacher) — a genuine *low one-step action-sensitivity* task, so the absolute
    advantage is tiny for BOTH actors and the σ-gating decides the gap. **Caveat:** a high-action-
    sensitivity task (large `‖∇_a Q‖`) would showcase the gating more cleanly than swingup.
- **PURE-DOC vs CARRYOVER head-to-head (settles "did the mixing cause it?"): NO.** Added `pure_doc` mode
  = the documentation *exactly* — single NON-conditioned net (β=1 fixed), iterative refinement (one ITM
  tilt step/update, accumulates), no β-sweep, no b0 anchor. Ran pure vs β-cond-sweep, same seed/config,
  from scratch on swingup. **Pure → a perfectly stable fixed point at *exactly* 75** (zero variance,
  6k→84k+); the carryover β-sweep is only *noisier* (wanders 27–185), not better. ⇒ the ~75 stall is
  **intrinsic to the tilt objective**, not from my carryovers (β-conditioning etc. were vestigial once the
  critic became the surrogate; they added noise, no fix). The pure version's flat 75 is the cleanest
  evidence of a **stable suboptimal fixed point** of σ-gated tilt matching. Config: `alg.actor.pure_doc`.
