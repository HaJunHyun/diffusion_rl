# Comparison of Uploaded Diffusion RL Papers

The three papers attack **the same core problem from three angles**: how to optimize an
*expressive multi-step diffusion/flow policy* against a *learned value signal* without the
two classic pathologies — (a) numerically unstable / expensive backpropagation through the
denoising chain, and (b) intractable action likelihoods. They differ in the RL regime they
target (offline, online MaxEnt, on-policy massively-parallel) and in the mathematical tool
they use to dodge those pathologies (lean adjoint matching, reciprocal adjoint matching,
trajectory-level KL).

- **QAM** — Q-Learning with Adjoint Matching (Li & Levine, ICLR 2026)
- **AMDP** — Scalable MaxEnt RL for Diffusion Policies via Adjoint Matching (Thilges et al., KIT)
- **TruDi** — Trust-Region Diffusion Policies (Le et al., ICML 2026)

## High-level taxonomy

| Paper | RL setting | What diffusion generates | How reward/RL enters | Inference method | Main strength | Main weakness |
|---|---|---|---|---|---|---|
| **QAM** | Offline + offline-to-online (behavior-constrained) | A single (often action-*chunked*, h=5) action; flow-matching policy `f_θ` with behavior prior `f_β` | TD-learned ensemble critic; **lean adjoint matching** toward `π_β·exp(τQ)`; critic gradient `∇_aQ` is the adjoint boundary, propagated with the *frozen* `f_β` (no BPTT through `f_θ`) | Multi-step flow ODE/SDE (T=10); practical 1-step (QAM-FQL) / action-edit (QAM-EDIT) variants for acting & value targets | Unbiased, BPTT-free policy *extraction* that actually uses the critic's first-order info; provably converges to `π_β·exp(τQ)` | Support ceiling of `π_β·exp(Q)`; needs good offline coverage; per-domain `τ` tuning; still multi-step NFE |
| **AMDP** | Online MaxEnt RL (on-policy ×63 envs + off-policy ×7 DMC) | A single action as terminal marginal of a state-conditioned SDE from Dirac `X_0=0`; erf squashing to `[-1,1]^d` | Soft critic (TD-λ, HL-Gauss); **reciprocal adjoint matching** toward `exp(Q/α)`; drift regresses onto the Q-score `∇_aQ/α`; entropy via a kinetic-energy lower bound | Multi-step Euler–Maruyama SDE (default 16, up to 128); optional Best-of-N (N=16, argmax Q) | **Simulation-free, BPTT-free** update whose cost is *decoupled from the # diffusion steps* → scales to a 106M-param actor; ~10% overhead vs Gaussian REPPO | Entropy only lower-bounded; Q-score quality is the bottleneck; BoN invites reward-hacking; inference NFE still multi-step |
| **TruDi** | Massively-parallel **on-policy** MaxEnt RL, from scratch | A single action as the τ=0 endpoint of a reverse VP-SDE; 8 denoising steps | Learned **entropy-augmented distributional** Q (TD-λ, HL-Gauss); **pathwise** policy gradient *through* the denoising chain; **trajectory-KL trust region** (DPI upper bound on the intractable marginal-action KL) | Stochastic SDE during training; deterministic **probability-flow ODE** with score scaling `c=1.0` at evaluation (> SDE > best-of-K) | First tractable **trust region over the entire diffusion trajectory**, unlocking stable on-policy diffusion RL at parallel-sim throughput; demonstrated multimodality | Trajectory-KL bound is loose (gap = conditional KL); slowest per step; BPTT through chain; on-policy sample efficiency; pixels/sim-to-real untested |

## Common pattern (what recurs across all three)

1. **The diffusion model *is* the reactive policy** — it generates one action per environment
   step, conditioned on the state. None is a planner, dynamics model, or open-loop trajectory
   generator (the opposite design choice from Diffuser / Decision Diffuser in `related_work.md`).
2. **An explicit learned critic is kept.** All three are actor-critic with a `Q(s,a)`; none is
   critic-free conditional generation or pure classifier guidance. The RL signal that drives the
   policy is, in every case, the **critic's action gradient `∇_a Q`** (directly as a regression
   target in QAM/AMDP, or via a pathwise gradient in TruDi).
3. **The target is an exponentially-tilted (Boltzmann) policy.** QAM: `π_β·exp(τQ)`; AMDP:
   `exp(Q/α)`; TruDi: projection onto `exp(Q/α)`. QAM adds a *behavior* constraint (offline);
   AMDP and TruDi add an *entropy* term (online MaxEnt).
4. **They all engineer around the same two obstacles:** unstable/expensive BPTT through the
   sampler, and intractable likelihoods/entropy. QAM and AMDP eliminate BPTT entirely via
   adjoint matching (regress the drift onto a propagated `∇_aQ`); TruDi keeps the pathwise
   gradient but makes the *trust region and entropy tractable* by factorizing over the
   denoising chain.
5. **Robust critics are treated as load-bearing.** Distributional (HL-Gauss) and/or ensemble +
   pessimism critics appear in all three, and all three explicitly name **critic-gradient
   quality** as a key failure surface.
6. **A stability/constraint mechanism is always added.** QAM: behavior-KL tilt (+ Wasserstein
   variants); AMDP: L2-on-drift trust region; TruDi: trajectory-KL trust region. The lesson is
   consistent — naive value maximization through a diffusion policy is unstable without one.
7. **Inference is still multi-step (NFE 8–16+), and all three flag few-step sampling /
   distillation as future work.** AMDP decouples *training* cost from step count but not
   *inference*; QAM's 1-step variants trade expressivity for speed.
8. **Bounded action spaces** are handled by construction (AMDP's erf squashing, TruDi's VP-SDE
   range, QAM's flow), but *task constraints beyond box bounds are not addressed by any of them*.

## Key differences

- **Policy vs trajectory vs action.** All three generate *actions* (reactive policies). None
  generates trajectories or plans — so trajectory-level credit assignment is left entirely to
  the critic.
- **Offline vs online.** QAM = offline / offline-to-online (depends on a dataset). AMDP =
  online MaxEnt (on- and off-policy). TruDi = on-policy *from scratch* (no dataset, no
  pretraining).
- **How the gradient/likelihood problem is solved.** QAM and AMDP use **adjoint matching**: no
  BPTT, the drift is regressed onto a propagated/clean `∇_aQ`. TruDi uses the **pathwise
  gradient through the chain** and instead makes the *trust region and entropy* tractable via
  the latent-variable (trajectory) factorization. This is the deepest methodological split.
- **Adjoint flavor.** QAM's *lean* adjoint propagates `∇_{a_1}Q` backward using only the
  **frozen base flow `f_β`** (its key stability claim — `f_θ`'s Jacobian never appears). AMDP's
  *reciprocal* adjoint makes training **simulation-free** by resampling intermediates from a
  closed-form bridge given a stored terminal action. Same parent technique
  (Domingo-Enrich et al., 2025), different exploitation.
- **Trust-region / constraint granularity.** QAM constrains KL-to-*behavior* (implicit in the
  tilt; relaxed to Wasserstein for support mismatch). AMDP constrains an **L2 drift deviation**
  between consecutive policies. TruDi constrains a **trajectory-level KL** between old and new
  *denoising chains* (a provable upper bound on the marginal-action KL). Only TruDi's is a true
  policy-divergence trust region.
- **Entropy / exploration.** AMDP and TruDi are MaxEnt (entropy *lower bounds*: kinetic energy
  for AMDP, trajectory-DPI for TruDi). QAM is not MaxEnt offline (behavior-KL instead), but
  QAM-EDIT adds a SAC-style entropy term that doubles as the online exploration driver.
- **Short- vs long-horizon.** QAM targets long-horizon, **sparse-reward** OGBench (50 tasks);
  AMDP/TruDi target shorter-horizon **dense-reward** continuous control (DMC / IsaacLab /
  Humanoid). Long-horizon credit assignment is a QAM stress point (p44 ≈ 0) and an
  un-stressed assumption for the other two.
- **Inference cost.** TruDi: 8 NFE (ODE eval). AMDP: 16 NFE (up to 128 hard tasks) + optional
  ×16 for BoN. QAM: T=10 forward + a backward adjoint pass *per training step*, but the
  practical actor is the cheap 1-step/edit variant.
- **Dataset-quality dependence.** QAM is heavily dependent on offline action coverage (the
  source of its support ceiling). AMDP and TruDi have *no* dataset dependence — but inherit the
  cost of online interaction / massive parallelism instead.
- **Evaluation ecosystems** differ entirely (OGBench vs MuJoCo Playground/DMC vs
  IsaacLab/Humanoid-Bench), so **there is no head-to-head comparison among the three** — a gap
  in itself (see `research_problems.md`, Problem 1).

## What each paper assumes

**QAM assumes:**
- Access to an **offline dataset** with adequate action coverage (the behavior prior `π_β` and
  the support ceiling both ride on this).
- A learnable, reasonably-calibrated critic whose **clean-action gradient** `∇_{a_1}Q` is
  informative (it is the adjoint boundary condition).
- The behavior flow `f_β` is well-estimated (the lean adjoint depends *only* on `f_β`).
- A behavior-KL constraint is acceptable, i.e. the optimal action lies (mostly) within the
  data support; otherwise the Wasserstein relaxation is needed.
- Sparse, moderate-horizon reward is tolerable; per-domain temperature `τ` can be tuned.

**AMDP assumes:**
- **Online interaction / a simulator** (it is an online MaxEnt method; no static dataset).
- A **memoryless reference** (Dirac `X_0=0`) for the simulation-free reciprocal sampling; the
  Gaussian-prior / offline-to-online case needs a singular OU schedule + time truncation.
- A soft critic whose **Q-score `∇_aQ`** is accurate enough to be a regression target.
- A hand-set **target entropy** for temperature auto-tuning, and that the **kinetic-energy
  entropy lower bound** is tight enough to calibrate exploration.
- Throughput from parallel environments (the scalability story is about *update* cost).

**TruDi assumes:**
- A **massively parallel simulator** (thousands of GPU envs) — its competitiveness rests on
  parallelism compensating for on-policy sample inefficiency.
- **On-policy, from-scratch** training with **low-dimensional proprioceptive** state and MLP
  backbones (pixels untested).
- The **trajectory-KL upper bound** is a usable proxy for the true marginal-action KL (it is
  loose; justified empirically, not theoretically).
- A learnable entropy-augmented distributional Q via TD(λ); dense-ish reward suitable for
  MaxEnt; per-suite HL-Gauss range/bin tuning.

## Where the assumptions may break

- **QAM — narrow/biased offline data:** the `π_β·exp(Q)` ceiling means optimal-but-rare actions
  are unreachable (empirically, puzzle-4x4 ≈ 0 without 10× data); under sparse coverage the
  critic's gradient at clean actions is also unreliable. **Real-time control:** the multi-step
  NFE and the per-domain `τ` sweep break deployment ergonomics.
- **AMDP — no/expensive simulator:** as a fully online method it has no offline fallback;
  sample cost dominates when interaction is expensive. **Loose entropy bound:** if the
  kinetic-energy surrogate is loose, the auto-tuned temperature mis-calibrates exploration.
  **Best-of-N:** as the critic sharpens, argmax-Q over samples becomes reward-hacking. **OU
  schedule near τ=1:** the offline-to-online extension's bridge variance blows up, and it is
  only lightly validated.
- **TruDi — no massive parallelism:** without thousands of envs, on-policy sample inefficiency
  re-emerges and the wall-clock advantage evaporates. **Loose trust region:** the realized
  marginal KL can exceed `ϵ` even when the surrogate is satisfied (gap = conditional KL over
  latents, generally nonzero). **Distribution shift beyond proprioception:** pixels and
  sim-to-real, where old/new policies and data diverge most, are untested. **Multimodal
  balance:** PushT Behavior Entropy 0.32 (vs ideal 1.0) shows residual mode imbalance.
- **Shared:** all three lean on a **TD/TD-λ critic for long-horizon credit assignment** — the
  diffusion machinery does nothing for it, so all degrade where *value learning* (not policy
  extraction) is the bottleneck. All three pay **multi-step inference NFE**, so all break
  high-frequency real-time control without a fast sampler.
