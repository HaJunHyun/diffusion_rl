# TruDi Reproduction Plan

How to build a repo that reproduces **"Trust-Region Diffusion Policies for Massively
Parallel On-Policy RL" (TruDi)** — arXiv **2606.15260** (Le, Celik, Blessing, Hoang,
Voelcker, Brunnbauer, Richter, Volpp, Neumann; ICML 2026). Source notes:
`paper_notes/trudi.md`, `paper_notes/comparison.md`.

> **Correction:** the arXiv id flagged in `paper_notes/trudi.md` (`2606.15206`) is wrong —
> it points to an unrelated economics paper. The real one is **`2606.15260`**. Update the note.

---

## 0. The two facts that determine everything

1. **There is no official TruDi code release** (checked arXiv, PMLR, the ALRhub GitHub org,
   and all author pages — nothing, and no "code coming soon"). So this is a *reimplementation*,
   not a `git clone && run`.
2. **TruDi = REPPO + a diffusion policy.** The paper explicitly says it adapts its machinery
   "to the on-policy setting, as in REPPO," two TruDi authors (Voelcker, Brunnbauer) are core
   REPPO authors, and REPPO already ships the *exact* stack TruDi reuses: pathwise gradients,
   HL-Gauss distributional critic (151 bins), TD(λ), a KL trust region with **auto-tuned dual
   λ and entropy temperature**, LayerNorm, and the parallel-sim plumbing for all four
   benchmarks. **The entire reproduction is: swap REPPO's Gaussian actor for an 8-step VP-SDE
   diffusion actor, and replace its closed-form Gaussian KL with a trajectory-level KL.**

**Anchor repo:** `https://github.com/cvoelcker/reppo` (JAX + PyTorch, MIT, Hydra configs).
**Secondary reference** (diffusion policy in JAX/Flax, same lab): `https://github.com/ALRhub/DIME`.
**Distributional critic reference:** HL-Gauss / "Stop Regressing" (arXiv 2403.03950) — already
implemented inside REPPO (`hl_gauss: true`, `num_bins: 151`).

---

## 1. Hardware verdict for THIS machine

Detected: **8× RTX 3090 (24 GB)**, driver 570.153, **CUDA 12.8**, Ubuntu 22.04, 377 GB RAM,
11 TB free disk. Verdict per benchmark suite:

| Suite | Framework | Feasible here? | Priority |
|---|---|---|---|
| **MuJoCo Playground** (DMC + Humanoid locomotion) | **JAX/MJX** | ✅ Ideal — `pip`-only, 8k+ envs/GPU, trains in minutes | **Start here** |
| **ManiSkill3** | PyTorch (SAPIEN/PhysX) | ✅ Light (~3.5 GB VRAM/128 envs); needs Vulkan ICD setup | Phase 6a |
| **IsaacLab** | PyTorch (Isaac Sim) | ⚠️ Possible — 3090 *has* RT cores & 24 GB (≥16 needed); but heaviest: Isaac Sim 5.x, 50–500 GB disk, fragile headless | Phase 6b (last) |
| **Humanoid-Bench** | **CPU** MuJoCo | ⚠️ Real tasks are single-env CPU (NOT GPU-parallel) — odd one out | Optional / lowest |

**Framework split is the key constraint:** MuJoCo Playground is JAX; ManiSkill3 + IsaacLab are
PyTorch. REPPO has **both** a JAX (`src/jaxrl/reppo.py`) and a PyTorch (`src/torchrl/reppo.py`)
implementation, but you'll write the diffusion actor **twice** (Flax, then Torch) to cover all
suites. Plan around doing JAX first and porting only if/when you reach ManiSkill/IsaacLab.

You have 8 GPUs → run seeds/tasks in parallel (one task-seed per GPU). The full grid
(≈30 tasks × 10 seeds × a few ablations) is very tractable here.

---

## 2. Recommended strategy

- **Build on REPPO, do not start from scratch.** Fork `cvoelcker/reppo`, add a `trudi`
  variant alongside `reppo`, reuse its critic/env/eval code unchanged.
- **JAX-first, MuJoCo Playground-first.** It's the lightest stack, it's REPPO's primary path,
  and it covers DMC (20) + Humanoid (4) — over a third of the paper's 73 tasks and all the
  headline claims (multimodality, humanoid gains).
- **Reproduce a vanilla REPPO run before touching diffusion** — that validates the whole
  sim+stack+eval pipeline on this box against REPPO's published result CSVs (already in the
  repo under `results/mujoco_playground/`).
- **Defer the hard sims.** ManiSkill3 then IsaacLab only after the JAX reproduction is solid.

---

## 3. Phased build plan

### Phase 0 — Stand up & validate the skeleton (≈1–3 days)
- [ ] Install `uv`; `git clone https://github.com/cvoelcker/reppo`; `uv sync` (Python 3.12;
      pulls `jax[cuda12]==0.5.2`, `flax`, `optax`, `distrax`, `playground`, `mani-skill`,
      `torch`, `rliable`, `hydra`, `wandb`). Confirm `python -c "import jax; print(jax.default_backend())"` → `gpu`.
- [ ] Set `XLA_PYTHON_CLIENT_MEM_FRACTION` and `CUDA_VISIBLE_DEVICES` per-run so 8 GPUs are
      used independently; on Ampere set `JAX_DEFAULT_MATMUL_PRECISION=highest` (REPPO/Playground
      stability note).
- [ ] Run baseline: `python src/jaxrl/reppo.py env=mjx_dmc experiment_override=mjx_dmc_small_data`
      on ~3 DMC tasks (e.g. CheetahRun, WalkerRun, CartpoleSwingup).
- [ ] **Gate:** your REPPO curves match `results/mujoco_playground/*.csv` within seed noise.
      If not, fix the environment before writing any new code. (Heads-up: REPPO's README warns
      some MuJoCo Playground **Humanoid** tasks can NaN upstream — expect occasional reruns.)
- [ ] Stand up the eval harness now: `rliable` IQM + 95% stratified-bootstrap CIs over seeds,
      and a plotting script. (rliable is already a dependency.)

### Phase 1 — The diffusion actor (the core TruDi delta) (≈1–2 weeks)
Implement a drop-in replacement for REPPO's Gaussian actor (`src/networks/`), in Flax:
- [ ] **Forward process:** Variance-Preserving (VP) SDE / OU noising; **cosine β-schedule**.
- [ ] **Denoiser network:** Residual MLP, **3×512**, GeLU, LayerNorm, **Fourier time embedding**;
      noise/score parameterization `ε_θ(a_τ, s, τ) ≈ ∇log π^τ(a_τ|s)`. (Matches REPPO's
      `num_actor_layers=3`, `actor_hidden_dim=512`, `use_actor_norm=true`.) Use **DIME's**
      diffusion-actor code as the reference implementation.
- [ ] **N = 8 denoising steps** (paper: saturates at 8; T=1 fails to learn).
- [ ] **Training sampler:** stochastic reverse SDE (needed for exploration).
- [ ] **Eval sampler:** deterministic **probability-flow ODE** with score scaling **c = 1.0**
      (paper: ODE(c=1.0) > SDE > best-of-K).
- [ ] **Gate:** as a sanity check, behavior-clone a toy multimodal target and confirm the
      actor recovers both modes (proves the diffusion plumbing before adding RL).

### Phase 2 — Trajectory-KL trust region + entropy + duals (≈1–2 weeks)
Replace REPPO's closed-form Gaussian KL/entropy with the diffusion-trajectory versions:
- [ ] **Trajectory-KL estimate** `c(s) = (1/K) Σ_j Σ_n log[π̄_old^{n-1|n} / π_θ^{n-1|n}]`
      over K sampled denoising chains (Eq. 20) — the data-processing-inequality upper bound on
      the intractable marginal-action KL.
- [ ] **Split policy loss** (Eq. 19): if `c(s) ≤ ε` optimize `h` (entropy/denoising-alignment − Q);
      if `c(s) > ε` optimize only the penalty `g = λ·c(s)`. Use ε in **[0.1, 0.4]** (start 0.1,
      = REPPO `kl_bound`).
- [ ] **Entropy lower bound** `l_{π_θ}` (Eq. 12) feeding the **entropy-augmented, diffusion-
      redefined Q** (Eq. 13).
- [ ] **Critic:** keep REPPO's HL-Gauss distributional critic (151 bins, per-suite [vmin,vmax]),
      TD(λ) targets (λ=0.95), LayerNorm on first hidden layer — only the *entropy term in the
      target* changes.
- [ ] **Dual ascent** for entropy temperature **α** (toward target entropy) and Lagrange **λ**
      (toward ε) — reuse REPPO's dual machinery.
- [ ] Wire it as `src/jaxrl/trudi.py` + `config/trudi.yaml` (inherit `config/env/*` and
      `config/experiment_overrides/*`).

### Phase 3 — Minimal viable reproduction (≈1 week + compute)
- [ ] DMC subset (~6–8 tasks incl. sparse-reward + Walker/Cheetah/Humanoid-run), **10 seeds**.
- [ ] **Gate (the headline claims):** (a) TruDi ≥ REPPO IQM on DMC; (b) on a symmetric task
      (PushT / StackCube) TruDi shows multimodality — **Behavior Entropy** ≈ 0.32 / 0.87 vs
      Gaussian REPPO's 0.0 (Table 1); (c) ablation: T=1 fails, T=8 works.

### Phase 4 — Full MuJoCo Playground + ablations (≈1–2 weeks + compute)
- [ ] All DMC (20) + Humanoid locomotion (4: G1/T1 flat+rough). Target the *clear* humanoid gap
      over REPPO (the paper's strongest result).
- [ ] Ablations from the paper: denoising steps T∈{1,4,8,16}; ε∈{0.01,0.1,0.2,0.4,∞};
      eval sampler ODE vs SDE vs best-of-K; matched-wall-clock vs REPPO (extend REPPO to 150M
      steps to show TruDi's gain isn't a compute artifact).

### Phase 5 — Baselines for the head-to-head (parallel with 3–4)
- [ ] **REPPO** (have it), **PPO** (RSL-RL or Brax PPO via Playground), **SPO**.
- [ ] **DIME** — `https://github.com/ALRhub/DIME` (JAX, run on-policy as the paper does).
- [ ] **DPPO** — `https://github.com/irom-princeton/dppo` (PyTorch; note it's fine-tuning-oriented).
- [ ] **FPO** — `https://github.com/akanazawa/fpo`, the **`playground/` (JAX)** subdir (DMC).
      ⚠️ avoid name-collision repos `amazon-far/fpo-control` and `MFPolicy/MFPO` (different papers).
- [ ] Run all under the *same* eval protocol (IQM/CIs, 10 seeds) for a fair comparison.

### Phase 6 — Scale to the PyTorch sims (only if going for full 73 tasks)
- [ ] **6a ManiSkill3:** use REPPO's `src/torchrl/reppo.py` (`env=maniskill`); **port the
      diffusion actor to PyTorch**. Set up Vulkan ICDs (`nvidia_icd.json` etc.) — the usual
      headless blocker; the `maniskill/base` Docker image is the safe path.
- [ ] **6b IsaacLab (heaviest, last):** Isaac Sim 5.x + ≥50 GB disk; use the
      `cvoelcker/rsl_rl` PyTorch bridge (linked from REPPO's README) which targets IsaacLab.
      Validate against REPPO's `results/isaac/*.csv`.
- [ ] **6c Humanoid-Bench (optional):** CPU-MuJoCo, not GPU-parallel — low ROI; include only
      for completeness.

---

## 4. Proposed repo layout

```
trudi/                      # fork of cvoelcker/reppo
├── src/
│   ├── jaxrl/
│   │   ├── reppo.py        # upstream baseline (keep for sanity/ablation)
│   │   └── trudi.py        # NEW: diffusion actor + trajectory-KL loop
│   ├── torchrl/            # later (Phase 6): trudi.py torch port
│   ├── networks/
│   │   └── diffusion_actor.py   # NEW: VP-SDE ResMLP denoiser (ref: ALRhub/DIME)
│   ├── env_utils/          # upstream env wrappers (mjx_dmc, mjx_humanoid, maniskill, isaaclab)
│   └── normalization.py, util.py   # upstream
├── config/
│   ├── trudi.yaml          # NEW algorithm config (N=8, cosine β, ε, dual LRs, c=1.0)
│   ├── env/                # upstream: mjx_dmc / mjx_humanoid / maniskill / isaaclab / brax
│   └── experiment_overrides/   # per-suite data/scale presets
├── analysis/               # NEW: rliable IQM/CI plots, behavior-entropy metric
└── results/                # your runs; mirror upstream CSVs for diffing
```

Launch (after Phase 1–2): `python src/jaxrl/trudi.py env=mjx_dmc experiment_override=mjx_dmc_small_data seed=0`.

---

## 5. Evaluation protocol (match the paper)
- **Metric:** Interquartile Mean (IQM) of episode return, **95% stratified bootstrap CIs**,
  **10 seeds** (Agarwal et al. / `rliable`). Plus success rates where defined.
- **Multimodality:** Behavior Entropy (normalized [0,1], base-2, |modes|=2) on PushT/StackCube.
- **Compute fairness:** report wall-clock; include the matched-wall-clock control (TruDi vs
  REPPO at equal time, and REPPO extended to 150M steps).

---

## 6. Risk register / unknowns to resolve

**Numbers NOT pinned by the paper (the OCR note flags these) — get from a code release or email the authors:**
- `K` = number of denoising chains used to estimate `c(s)`.
- Dual-ascent learning rates for α and λ; exact **target entropy**.
- Per-suite HL-Gauss `[vmin, vmax]` (REPPO uses ±10 humanoid / ±15 ManiSkill as a starting guess).
- Cosine-β schedule constants; exact score-scaling note (`c>1/2` vs the used `c=1.0`).
- Exact per-suite task list — the note shows **73 total** but inconsistent per-suite counts
  (DMC 20 / ManiSkill 13–14 / IsaacLab 6 / Humanoid 4 / Humanoid-Bench 27–36). Pin this early.

**Engineering risks:**
- MuJoCo Playground Humanoid NaN instability (REPPO README) → expect occasional reruns.
- The trajectory-KL bound is loose (gap = conditional KL, Eq. 29); if the trust region behaves
  oddly, instrument the realized vs surrogate KL.
- ManiSkill Vulkan ICD setup and IsaacLab Isaac-Sim install are the classic headless blockers.
- **Watch for an official TruDi code drop** (ALRhub) — it would supersede most of Phases 1–2.

---

## 7. Effort estimate (single developer, this 8×3090 box)
- Phase 0: 1–3 days · Phases 1–3 (core + MVP on DMC): **2–4 weeks** · Phase 4–5 (full
  Playground + baselines): **2–4 weeks** · Phase 6 (PyTorch ports + IsaacLab): **2–6 weeks**.
- **Full 73-task reproduction ≈ 2–4 months.** A *credible* reproduction of the headline claims
  (DMC + Humanoid in JAX, with baselines) is achievable in **~4–6 weeks**.

**Recommended stopping points:** Phase 3 = "method works, headline claims reproduce";
Phase 4–5 = "publishable JAX reproduction"; Phase 6 = "full paper."
