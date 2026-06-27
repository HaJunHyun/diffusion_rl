# Q-Learning with Adjoint Matching (QAM)

## Bibliographic info
- Title: Q-Learning with Adjoint Matching (QAM)
- Authors: Qiyang Li, Sergey Levine (UC Berkeley)
- Year / venue: ICLR 2026 (conference paper / poster)
- Link, if available: arXiv:2601.14234 (https://arxiv.org/abs/2601.14234); OpenReview https://openreview.net/forum?id=vd4eNAdtO6; code at https://github.com/ColinQiyangLi/qam

## One-sentence summary
QAM is a TD-based actor-critic algorithm that extracts an expressive flow/diffusion policy from a learned Q-function by using *adjoint matching* (memoryless stochastic optimal control) to convert the critic's action gradient into a stable, per-denoising-step regression target, recovering the optimal behavior-constrained policy `π_θ ∝ π_β · exp(τ Q)` without backpropagating through the denoising chain.

## Problem setting
- **RL problem:** Continuous-action policy learning where the policy class is an expressive flow-matching (or diffusion) model. The central difficulty is *policy extraction* — optimizing a multi-step denoising policy against a parameterized critic `Q(s,a)`.
- **Setting:** Primarily **offline RL** (pre-train on a fixed dataset `D`) and **offline-to-online RL** (fine-tune the offline-pretrained policy + critic via online interaction). The same objective is used for both phases; online uses a mixed offline+online replay buffer with no reweighting. The authors note the adjoint-matching policy-extraction idea also applies to pure online RL.
- **Role of the diffusion/flow model:** It *is* the policy. A flow-matching velocity field `f_β` models the behavior prior `π_β`; a second velocity field `f_θ` is the learned policy `π_θ`, fine-tuned to climb the critic while staying close to `π_β`. The diffusion model is not a planner, dynamics model, or value-guided sampler — it is the actor whose denoising trajectory generates actions.

## Main idea
Single-step Gaussian policies (SAC/TD3) are easy to optimize because you can backprop the critic's action gradient `∇_a Q(s,a)` through the reparameterized policy. Flow/diffusion policies are far more expressive (multimodal) but require backprop through the *entire* multi-step denoising ODE/SDE, which is numerically unstable: ill-conditioned `∇_a f_θ` compounds across steps. Prior work either (1) throws away the action gradient and uses only the scalar value (advantage weighting, e.g. FAWAC) — efficient-but-weak, or (2) distills the multi-step policy into a one-step approximation (FQL) — stable-but-less-expressive, or (3) applies classifier-style guidance with `∇_a Q` at *noisy* intermediate actions — biased because the critic is only trained on clean in-distribution actions.

QAM's insight: the target policy `π_θ ∝ π_β exp(τ Q)` is exactly the "tilt distribution" that **adjoint matching** (Domingo-Enrich et al., 2025) was designed to produce when fine-tuning a base generative model. Adjoint matching reformulates the stochastic optimal control (SOC) problem with a *memoryless* noise schedule and a *lean adjoint state*, giving a per-step squared-loss regression objective whose gradient does **not** flow through `f_θ`'s denoising chain — the adjoint (the propagated `∇_a Q`) is computed using only the *frozen base* velocity field `f_β`. This yields stability (no BPTT through the optimized model) while preserving full multi-step expressivity, and is provably unbiased: at the optimum the policy is exactly the behavior-regularized optimal policy.

## Technical method
- **Diffusion object:** A flow-matching *policy* — a state-conditioned velocity field `f_θ(s, a_t, t)` whose denoising ODE/SDE generates actions. A separate behavior flow `f_β(s, a_t, t)` models the prior.
- **What is trained:**
  1. `f_β` — behavior prior, standard flow-matching (BC) loss on dataset actions.
  2. `f_θ` — the policy, trained with the *adjoint-matching* loss to align with `π_β exp(τ Q)`.
  3. `Q_ϕ` — ensemble of K=10 critics, trained with TD backup using a pessimistic (mean − ρ·std) target; target actions sampled from `f_θ`.
  All three are trained jointly (no separate BC pre-training stage), following FQL.
- **What is sampled at inference:** Actions via the memoryless SDE / ODE integration of `f_θ` over `t ∈ [0,1]`, discretized with T=10 Euler steps (more steps give no gain). For the two practical variants, a downstream 1-step / edit policy is used to act and to compute value targets.
- **Objective:** The "lean" adjoint-matching loss (Eq. 21): for SDE trajectories `{a_t}`, regress the scaled velocity-field residual onto the negated lean adjoint state `g̃_t`. Combined with TD critic loss (Eq. 23/26).
- **How RL signal is incorporated:** Via the **critic's action gradient** `∇_a Q(s, a_1)`, which sets the boundary condition of the adjoint ODE (`g̃_1 = −τ ∇_{a_1} Q_ϕ(s, a_1)`) and is back-propagated through the denoising trajectory *using `f_β`'s Jacobian-vector products* to produce step-wise targets. This is Q-learning + adjoint-matching policy extraction — not pure value guidance, not BC, not planning. The temperature `τ` (state-independent in practice) trades off return vs. staying near the behavior prior.

## Key equations
- **Target / behavior-constrained optimal policy (Eq. 15–16, 20):**
  `argmax_π E_{a∼π}[Q(s,a)]  s.t.  D_KL(π ∥ π_β) ≤ ε(s)`  ⟺  `π*(a|s) ∝ π_β(a|s) · exp(τ(s) Q_ϕ(s,a))`.
  *Intuition:* maximize value but stay KL-close to the data-supported behavior; the Lagrangian solution is an exponentially-tilted (Boltzmann-reweighted) version of the behavior policy. `τ` is the inverse temperature controlling constraint strength. This is the optimum QAM provably converges to.

- **Memoryless forward SDE (Eq. 7, 19):**
  `da_t = (2 f_θ(s,a_t,t) − a_t/t) dt + sqrt(2(1−t)/t) dB_t`.
  *Intuition:* a marginal-preserving SDE (same marginals as the flow ODE) whose special "memoryless" noise schedule makes `a_0` and `a_1` independent. This independence is what lets the SOC objective have the clean tilt-distribution optimum and makes the lean-adjoint simplification valid.

- **SOC objective (Eq. 18):**
  `L(θ) = E[ ∫_0^1 (1/σ_t²) ‖f_θ(s,a_t,t) − f_β(s,a_t,t)‖² dt − τ(s) Q_ϕ(s,a_1) ]`.
  *Intuition:* the "control cost" keeps `f_θ` near `f_β`; the terminal reward `Q(s,a_1)` pulls generated actions toward high value. Minimizing it directly = BPTT through the SDE → unstable. QAM does *not* optimize this form directly.

- **Lean adjoint state ODE (Eq. 13, 22):**
  `dg̃_t = −∇_{a_t}[2 f_β(s,a_t,t) − a_t/t] · g̃_t dt`, with boundary `g̃_1 = −τ ∇_{a_1} Q_ϕ(s,a_1)`.
  *Intuition:* start from the critic's clean-action gradient at `a_1` and propagate it backward through the denoising trajectory **using only the frozen base flow `f_β`** (via VJPs). Because `f_θ`'s Jacobian never appears, its possible ill-conditioning cannot compound/destabilize the gradient w.r.t. θ. This is the crux that distinguishes QAM from BPTT/BAM.

- **Adjoint-matching policy loss (Eq. 14, 21):**
  `L_AM(θ) = E_{s,{a_t}}[ ∫_0^1 ‖ 2(f_θ(s,a_t,t) − f_β(s,a_t,t))/σ_t + σ_t · g̃_t ‖² dt ]`.
  *Intuition:* a plain per-step squared regression that pushes the policy's velocity-field deviation from the prior to match the (scaled) adjoint signal carrying the critic gradient. No backprop through the denoising chain of `f_θ`. At convergence (`∂L_AM/∂f_θ = 0`) the policy is exactly `π_β exp(τQ)` (Proposition 1).

- **TD critic backup with pessimistic ensemble (Eq. 26):**
  `L(ϕ_j) = (Q_{ϕ_j}(s,a) − r − γ[ Q̄_mean(s',a') − ρ Q̄_std(s',a') ])²`, `a' ∼ f_θ(s',·,·)`, K=10 critics.
  *Intuition:* standard Bellman target, made conservative by subtracting an ensemble-std penalty (Fang et al. 2025 / Ghasemipour et al. 2022) to curb overestimation on OOD actions.

- **Practical discretization (Eq. 24–25):** forward SDE via Euler step + noise; backward adjoint via `g̃_{t−h} ← g̃_t + h · VJP(∇_{a_t}(2 f_β − a_t/t), g̃_t)`. Element-wise parameter-gradient clipping at 1 for stability.

- **Relaxing the constraint beyond KL — Wasserstein variants (Eq. 27, 29–31):**
  Optimize `argmax_π E[Q] s.t. W_q(π, π_θ) ≤ σ_a`, using the QAM solution `π_θ` as the base.
  - **QAM-FQL** (q=2, L2): learn a 1-step noise-conditioned policy `μ_ω`, `L = E[ −Q(s,μ_ω) + α‖μ_ω − ODE(f_θ)‖² ]` (the BC term upper-bounds `W_2²(π_ω,π_θ)`).
  - **QAM-EDIT** (q=1, L∞): learn an action-edit policy `π_ω(Δa|s,a)` with `‖Δa‖_∞ ≤ σ_a` (tanh-squashed Gaussian, SAC-style entropy term, automatic temperature `η`), `L = E[ −Q(s, a+Δa) + η log π_ω(Δa|s,a) ]`.
  *Intuition:* the pure KL/behavior constraint cannot represent optimal actions with near-zero behavior probability (support mismatch); allowing actions that are *geometrically* close (in action space) to behavior actions relaxes this. QAM-EDIT is the best variant and the one used for online fine-tuning (its entropy term also aids exploration).

## Experiments
- **Benchmarks:** 10 OGBench domains × 5 tasks = 50 tasks. Locomotion/navigation: antmaze-large/giant, humanoidmaze-medium/large; manipulation: scene, puzzle-3x3, puzzle-4x4, cube-double/triple/quadruple. Long-horizon, **sparse-reward**. Manipulation domains use **action chunking** (chunk size h=5) → high-dim, highly multimodal action distributions, stressing policy extraction. Larger 100M datasets for c4 and p44. Also data-corruption study using `noisy` (manipulation) and `stitch` (navigation) datasets.
- **Baselines:** 13 representative methods in 5 groups — Gaussian (ReBRAC); Backprop (FBRAC = flow DQL with BPTT, FQL = 1-step distillation, BAM = QAM's own ablation using the *basic* adjoint/BPTT-equivalent objective Eq. 12); Advantage-weighted (FAWAC); Critic-gradient guidance (DAC, QSM augmented with BC, and three novel CGQL classifier-guidance variants: CGQL, CGQL-MSE, CGQL-Linex); Post-processing (DSRL noise-space RL, FEdit Gaussian edit policy, IFQL rejection sampling). RLPD added for online comparison.
- **Metrics:** Aggregated success/score over tasks (means with 95% bootstrap CIs, 12 seeds, 5000 bootstrap samples), reported at 1M offline steps; online sample-efficiency curves vs. environment steps.
- **Main result (offline):** QAM aggregated score **44**, beating all priors; QAM-FQL **45**, QAM-EDIT **46**. Next best are QSM (39) and ReBRAC (~39 on locomotion). Key ablation evidence: FAWAC (same optimum but discards action gradient) scores only **8**; BAM (same SOC optimum but BPTT/basic-adjoint instead of lean adjoint) scores **35**, showing the lean-adjoint formulation — not just the SOC optimum — is what matters. BAM ≈ FQL, suggesting BPTT is less harmful than previously reported in the best case but is implementation-sensitive.
- **Online fine-tuning:** QAM-EDIT is the most robust across the board; clearly best on cube-triple; competitive elsewhere (QSM beats it on antmaze-giant, FQL slightly better on ag, but both are much worse on other tasks).
- **Robustness:** On cube-triple-noisy, all baselines except BAM fail completely while QAM-EDIT only drops slightly; near-zero degradation switching navigate→stitch on locomotion.
- **Weak result / failure case:** On **puzzle-4x4 (p44)** QAM scores 0 (so do most baselines; QAM-EDIT recovers to ~3–9 only with the larger 100M dataset). Performance is highly sensitive to temperature `τ` (must be tuned per domain). The pure-KL QAM struggles on support-mismatch tasks, motivating the Wasserstein variants. ReBRAC (simple Gaussian) still beats flow methods on several locomotion tasks.

## Strengths
- **Theoretically grounded fix to a real pain point:** provides an *unbiased* policy-extraction objective (Proposition 1) that converges exactly to `π_β exp(τQ)`, unlike guidance methods (DAC/CGQL) whose approximations have no convergence guarantee, and unlike value-only methods (FAWAC) that waste the action gradient.
- **Uses first-order critic information without BPTT instability:** the lean adjoint depends only on the frozen `f_β`, so `f_θ`'s ill-conditioning cannot compound — empirically the +27-point gap over FAWAC and +9 over BAM isolates exactly this mechanism.
- **Full expressivity retained:** no distillation needed for the core method; handles multimodal action-chunked policies (h=5) which is where extraction is hardest.
- **Clean ablation design:** BAM is a near-perfect controlled ablation (same code, only the adjoint form differs), making the causal story credible.
- **Strong empirical breadth:** 50 tasks, 12 seeds, bootstrap CIs, data-corruption stress tests, and sensitivity analyses over τ, T, K, gradient clipping; two practical variants (QAM-FQL, QAM-EDIT) that further improve and enable online use.

## Limitations
- **Reliance on critic gradient quality is a double-edged sword:** the authors explicitly note that an ill-conditioned critic can still destabilize optimization; they mitigate with element-wise gradient clipping (shown to help in ablation) but call for a more principled value+gradient combination.
- **Support-mismatch ceiling:** pure QAM provably converges only to `∝ π_β exp(Q)`, so it cannot represent optimal actions with near-zero behavior probability — a fundamental reliance on adequate offline data coverage. The Wasserstein variants are heuristic relaxations (they approximate the intractable joint objective by reusing `π_θ` as the base), not exact.
- **High compute:** ~51,000 GPU-hours to reproduce the full table (5 hrs/run × 17 methods × 50 tasks × 12 seeds); ~3 hrs per single offline-to-online run on an A5000.
- **Per-domain temperature tuning:** `τ` has the largest effect and must be swept per domain (0.1×–10× sensitivity sweep) — no automatic schedule.
- **Multi-step sampling cost (NFE):** still a multi-step denoising policy (T=10 steps each for forward SDE and a backward adjoint pass with VJPs per training step); the practical 1-step/edit variants are partly motivated by reducing inference cost, reintroducing a (bounded) distillation/expressivity compromise.
- **Convergence guarantee is asymptotic and idealized:** Proposition 1 holds only "as long as `L_AM` is optimized to convergence (`∂L/∂f_θ=0`)"; no finite-sample, function-approximation, or off-policy TD guarantees, and no analysis of the coupled actor-critic dynamics.
- **Sparse, but moderate-horizon, benchmarks only:** strong on these tasks but p44 essentially unsolved without much larger data; long-horizon credit assignment still bottlenecked by the standard TD critic.
- **Pessimism heuristics needed:** depends on K=10 critic ensemble + std-penalty (ρ tuned, e.g. ρ=0 on humanoidmaze-large), i.e. inherits standard offline-RL overestimation fragility.

## Possible extension ideas
1. **Adaptive / state-conditioned temperature `τ(s)`:** since τ is the most sensitive knob and is currently a global constant, learn it per state (e.g., from critic-ensemble disagreement or a dual variable enforcing a target KL), removing per-domain tuning and tightening the constraint adaptively where data is sparse.
2. **Robust adjoint under ill-conditioned critics:** replace the raw boundary condition `−τ∇_a Q` with an uncertainty-aware / trust-region-clipped gradient (e.g., downweight by critic-ensemble std, or use natural-gradient/Fisher preconditioning), directly addressing the "double-edged sword" the authors flag, instead of blunt element-wise clipping.
3. **Pure online RL + exploration:** the paper only evaluates offline / offline-to-online. Test adjoint-matching policy extraction in from-scratch online RL, exploiting QAM-EDIT's entropy term, and study whether the memoryless-SDE stochasticity itself can serve as a structured exploration mechanism.
4. **Beyond the `π_β exp(Q)` support ceiling:** integrate the Wasserstein relaxation *inside* the adjoint-matching objective (rather than as a post-hoc second policy) — e.g., adjoint matching against a support-expanded prior, or a learned metric `d(a,ã)` so the geometric relaxation is task-aware.
5. **Real-robot action-chunking deployment:** the authors highlight initial success on action-chunked manipulation; extend QAM to real-world robot learning with vision observations and longer chunks, and study NFE/latency trade-offs (cheaper integrators, fewer flow steps, or distilled QAM-FQL for control-frequency constraints).

## Questions to ask after reading
- How does QAM behave when the critic is *badly* miscalibrated early in training? The lean adjoint uses a *clean-action* gradient `∇_{a_1} Q` as boundary condition — is this more or less robust than guidance methods that use noisy-action gradients, and can we characterize the failure mode quantitatively?
- The guarantee assumes `f_β` is the true behavior velocity field, but `f_β` is trained jointly and online (no separate stage). How much does an imperfect/drifting `f_β` bias the lean adjoint (which depends only on `f_β`) and thus the recovered policy?
- BAM (BPTT/basic adjoint) ≈ FQL and is only 9 points below QAM — how much of QAM's edge is the lean adjoint vs. the memoryless-SDE/SOC formulation vs. the pessimistic ensemble? Can the lean-adjoint trick be ported into other backprop-based methods to recover most of the gain?
- What is the actual wall-clock / per-step overhead of the backward VJP adjoint pass vs. plain BPTT, and how does it scale with action dimension and chunk size?
- Can the SOC/adjoint-matching framework be extended to *non-Boltzmann* targets (e.g., distributional RL, risk-sensitive, or constraint-as-cost objectives) while keeping the lean-adjoint stability?
- Is there a finite-time / finite-sample convergence result for the *coupled* QAM actor-critic loop, or only the asymptotic single-step Proposition 1? Could the actor's exact-optimum extraction worsen critic overestimation feedback loops?
- For p44 and other near-zero-score tasks, is the bottleneck value learning (long-horizon credit assignment) or policy extraction? (Park et al. 2024 argue value learning is the offline-RL bottleneck — does QAM's extraction improvement saturate against a weak critic?)

---
*Parsing notes:* The markdown was machine-converted from PDF and noisy. Equation subscripts/superscripts were collapsed (e.g. `∇ a Q` = `∇_a Q`; the memoryless schedule `σ_t = sqrt(2(1−t)/t)`); reconstructed from context and cross-checked against the appendix proof (Sec. G) and the adjoint-matching source (Domingo-Enrich et al., 2025). Table 1 numbers were mangled (e.g. cells like `4[39,041]` are "mean [CI_low, CI_high]" fragments); I report the reliably reconstructable aggregated scores (QAM 44, QAM-F 45, QAM-E 46, BAM 35, FAWAC 8, QSM 39) — per-task cell values in Table 1 should be treated as approximate. The arXiv ID printed in the PDF gutter was reversed/garbled; confirmed via web search as arXiv:2601.14234. Figure-region text (Figs. 1–4) was heavily out-of-order; method/equations were taken from the body (Secs. 3–4) and appendix, which parsed cleanly.
