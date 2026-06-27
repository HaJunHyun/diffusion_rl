# Scalable Maximum Entropy Reinforcement Learning for Diffusion Policies via Adjoint Matching

## Bibliographic info
- Title: Scalable Maximum Entropy Reinforcement Learning for Diffusion Policies via Adjoint Matching
- Authors: Serge Thilges, Onur Celik, Denis Blessing, Emiliyan Gospodinov, Gerhard Neumann (Autonomous Learning Robots, Karlsruhe Institute of Technology)
- Year / venue: 2026, preprint (arXiv). Correspondence: serge.thilges@kit.edu
- Link, if available: arXiv:2606.22630v1 [cs.LG], 12 Jun 2026 (https://arxiv.org/abs/2606.22630). Note: ID/date reconstructed from the noisy PDF header "6202 nuJ 12 ]GL.sc[ 1v03622.6062:viXra"; not yet confirmed via web index at time of writing, so verify before citing.

## One-sentence summary
AMDP (Adjoint Matching Diffusion Policy) trains expressive diffusion policies for maximum-entropy online RL by casting the MaxEnt policy-improvement step as a stochastic optimal control (SOC) problem and solving it with a simulation-free, backprop-through-time-free reciprocal adjoint-matching regression onto the Q-score, plus erf action squashing and a trust-region update for stability.

## Problem setting
- RL problem: continuous-control maximum-entropy RL (MaxEnt-RL) over a standard MDP (S, A, p, r, gamma) with the entropy-augmented return objective J_MaxEnt(pi) = E_pi[ sum_t gamma^t (r(s_t,a_t) + alpha * H(pi(.|s_t))) ].
- Setting: primarily **online RL** (both on-policy, 63 environments, and off-policy, 7 high-dim DMC dog/humanoid environments). It is *not* offline RL or pure imitation — the central pain point is that online RL has no static ground-truth action dataset, so score/bridge matching cannot be applied directly. The OU/Gaussian-prior extension (App. E.4) also enables offline-to-online bridging from a pretrained diffusion/flow policy.
- Role of the diffusion model: it **is the policy**. The action distribution pi(a|s) is defined implicitly as the terminal marginal of a state-conditioned generative SDE; sampling an action means simulating the SDE from a deterministic start X_0=0 to X_1, then squashing a = f(X_1). The diffusion process replaces the usual Gaussian actor to represent multi-modal action distributions.

## Main idea
For a fixed soft Q-function, the optimal MaxEnt policy is the energy-based density pi*(a|s) proportional to exp(Q(s,a)/alpha). The paper observes that finding a diffusion drift u whose terminal marginal equals this target, while minimizing kinetic cost, is exactly a Schrödinger-bridge / SOC problem (Eq. 7-8). Rather than (a) backpropagating reverse-KL through the entire denoising chain (huge memory, full simulation per gradient step), (b) importance-weighted/Q-weighted regression (does not scale to high-dim actions), or (c) truncated Langevin "Q-score" sampling (no finite-time guarantee), they import **Adjoint Matching** (Domingo-Enrich et al.) and its **Reciprocal** variant: a fixed-point regression loss whose unique fixed point is the optimal control, which (with a deterministic/memoryless initial condition) is *simulation-free* and requires only the Q-score evaluated at the terminal action. They additionally introduce **erf action squashing** (which makes the change-of-variables Jacobian term cancel into a constant, simplifying the loss) and a **trust-region** constraint to stabilize on-policy updates.

## Technical method
- Diffusion object: a state-conditioned generative **policy SDE** producing a single action vector (not a trajectory, not a planner, not a dynamics model). dX_tau = sigma(tau) u(X_tau, s, tau) dtau + sigma(tau) dB_tau, X_0 = 0 (Dirac prior), tau in [0,1], a = f(X_1) with f the erf squashing into [-1,1]^d.
- What is trained:
  1. The drift/control network u_theta(X_tau, s, tau) — the actor — via the AMDP regression loss (Eq. 15).
  2. A soft critic Q_phi(s,a) via a modified soft Bellman backup (Eq. 17) that uses an entropy *lower bound* surrogate L_ENT instead of the intractable diffusion-policy entropy. (Implementation uses TD-lambda returns and an HL-Gauss distributional critic, REPPO-style.)
  3. The temperature alpha is auto-tuned as a Lagrange multiplier against a target entropy (App. E.6), and the trust-region Lagrange multiplier lambda via dual descent.
- Sampled at inference: integrate the SDE with Euler-Maruyama (default 16 steps; ablated 4-128) from X_0=0 to X_1, squash a = erf(k X_1). Optional Best-of-N (AMDP-BoN): propose N=16 actions, pick argmax Q.
- Objective: the **reciprocal adjoint-matching (AMDP) loss** — an L2 regression of the drift onto the (scaled) Q-score target (Eq. 15), evaluated at intermediate states sampled directly from the terminal action via the reciprocal/bridge conditional, with a stop-gradient on u (no backprop through the SDE). Plus the trust-region penalty (Eq. 18-19).
- How RL signal enters: through the **Q-score**, grad_x Q^pi(f(X_1), s) / alpha, used as the regression target for the drift (a first-order / "value gradient" signal, like QSM but theoretically grounded as the AM fixed point rather than a biased score match). Policy improvement = one adjoint-matching solve toward exp(Q/alpha); policy evaluation = soft Bellman backup with the entropy lower bound. This is a soft policy-iteration / actor-critic, not behavior cloning, not classifier guidance, not planning.

## Key equations
- **Optimal MaxEnt policy (Eq. 4):** pi*(a|s) = exp(Q^pi(s,a)/alpha) / Z(s). The target the diffusion terminal marginal must match; Boltzmann distribution over actions, temperature alpha trading exploitation vs. entropy.
- **Policy SDE (Eq. 6):** dX_tau = sigma(tau) u(X_tau,s,tau) dtau + sigma(tau) dB_tau, X_0 ~ mu_0. Defines pi(a|s) implicitly as the terminal marginal; learning the drift u shapes the action distribution.
- **Schrödinger-bridge / SOC objective (Eq. 7-8):** min_u E[ integral 1/2 ||u||^2 dtau ] s.t. X_0 ~ mu_0, X_1 ~ pi*(.|s). With a *memoryless* reference (deterministic X_0=0, so X_0 ⟂ X_1) this decouples to the reverse-KL between path measures with terminal cost g(x,s) = log Pi^0_1(x|s) - (1/alpha) Q^pi(x,s). Intuition: among all SDEs hitting the target, pick the least-effort (minimum kinetic energy) one — the variational analogue of Eq. 5 in path space.
- **Adjoint-matching loss (Eq. 9):** L_AM(u) = E_{X~Pi^{u-bar}} integral 1/2 || u(X_tau,s,tau) - sigma(tau)(grad_x log Pi^0_1(X_1|s) + (1/alpha) Q^pi(X_1,s)) ||^2 dtau. A fixed-point regression: with stop-gradient on the sampling drift u-bar, the unique fixed point is the optimal control. No differentiation through the SDE.
- **Reciprocal adjoint-matching loss (Eq. 11):** same target, but the expectation over intermediates is taken under the reciprocal projection X_tau ~ Pi^0_{tau|1} (the uncontrolled bridge conditioned on the terminal sample). This makes training **simulation-free**: store terminal samples X_1 ~ Pi^{u-bar}_1 in a replay buffer and resample intermediate tau-states in closed form.
- **erf squashing (Eq. 14):** a = (erf(k x_i))_i, k = (2 integral_0^1 sigma^2(tau) dtau)^{-1/2}. Numerically stable bijection to [-1,1]^d; the specific k makes |det J_f| equal the reference Gaussian marginal density (up to a constant).
- **Simplified AMDP loss (Eq. 15):** L_AMDP(u) = integral_0^1 E_{X_1~Pi^{u-bar}_1, X_tau~Pi^0_{tau|1}} 1/2 || u(X_tau,s,tau) - sigma(tau) grad_x (1/alpha) Q^pi(f_erf(X_1),s) ||^2 dtau. Because the erf k-choice makes log( Pi^0_1 / |det J_f| ) constant (App. E.7, Eq. 79-80 give it = -log 2), the Jacobian-gradient term vanishes and the drift simply regresses onto the squashed Q-score. This is the practical training objective; structurally identical to score matching but with a Q-score target.
- **Conditional reciprocal bridge (Eq. 44):** Pi^0_{tau|1}(X_tau|X_1) = N( X_tau ; (sigma-bar_tau^2/sigma-bar_1^2) X_1, sigma-bar_tau^2(1 - sigma-bar_tau^2/sigma-bar_1^2) ), with sigma-bar_tau^2 = integral_0^tau sigma^2. Closed-form Gaussian — the mechanism enabling simulation-free intermediate sampling and cheap "batch repetition" (many tau per stored X_1, no extra SDE sim or Q-eval).
- **Entropy lower bound (Prop. 4.1, Eq. 16):** H(pi^u(a|s)) >= L_ENT(u) = -E integral 1/2 ||u||^2 dtau + log|det J_f^{-1}|. With erf squashing this collapses (Eq. 81) to L_ENT = -E integral 1/2 ||u||^2 + log 2, i.e. entropy is lower-bounded by (negative) diffusion kinetic energy relative to the uniform marginal H(U(-1,1)) = log 2 at zero control. Used as a tractable drop-in for the intractable marginal entropy.
- **Soft Bellman backup (Eq. 17):** (T^{pi^u} Q)(s,a) = r(s,a) + gamma E_{s',a'}[ Q(s',a') + alpha L_ENT^{s'}(u) ]. Standard soft backup with the entropy surrogate; shown to be a gamma-contraction (App. E.5, Eq. 67), giving policy-iteration convergence.
- **Trust-region constrained update (Eq. 18-19):** min_u L_AMDP s.t. E integral 1/2 || u - u_old ||^2 dtau <= eps, handled via a relaxed Lagrangian L_LAG = L_AMDP + lambda(L_TR - eps) with dual descent on lambda. Prop. 4.2: for any lambda >= 0 this preserves the unique fixed point of the unconstrained loss (does not bias the converged policy), it only damps step size.

## Experiments
- Benchmarks: 63 on-policy environments from MuJoCo Playground (DMC suite + humanoid locomotion), ManiSkill3 (table-top manipulation), HumanoidBench (high-dim whole-body manipulation); 7 off-policy high-dimensional DMC dog & humanoid tasks. All highly parallelized.
- Baselines: on-policy — REPPO, PPO, SPO (Gaussian); DPPO, FPO (diffusion w/ PPO-style clipped trust region); DIME (SOTA MaxEnt reverse-KL diffusion). Off-policy — DIME, QSM, Diff-QL, Consistency-AC.
- Metrics: interquartile mean (IQM) of return with 95% stratified-bootstrap CIs over 10 seeds (Agarwal et al. protocol); wall-clock runtime (Table 1, rollout vs. update time in ms).
- Main results:
  - On MuJoCo Playground DMC: matches DIME, slightly faster than REPPO in sample efficiency, comparable wall-clock to the (Gaussian) REPPO.
  - Humanoid locomotion: AMDP learns much faster early; REPPO slightly higher final return, but AMDP-BoN (N=16) surpasses all baselines. DIME does poorly here — paper attributes this to lack of a trust region.
  - HumanoidBench (high-dim): AMDP outperforms all baselines by a large margin even without Best-of-N — the headline scaling claim.
  - Off-policy DMC dog/humanoid: matches DIME, slightly faster on dog — AM objective is competitive with reverse-KL off-policy too.
  - Efficiency: only ~10% (~100 ms/iter) overhead vs. REPPO, *independent of diffusion step count*; reverse-KL is ~10x slower at 16 steps and ~72-80x slower at 128 steps. Proof-of-concept 106M-param actor (~300x larger) trained with low VRAM (App. G.1).
- Weak / failure cases: ManiSkill3 — AMDP, DIME, REPPO roughly tied (no advantage). Humanoid-locomotion final return slightly below REPPO unless BoN is used. Without the trust region (eps = infinity) on-policy performance drops sharply; eps too small (0.01) converges slowly. Fewer diffusion steps degrade final performance on complex humanoid tasks (they benefit from more steps).

## Strengths
- **Simulation-free, backprop-free policy update**: reciprocal AM lets the drift regress onto a stored Q-score with closed-form intermediate sampling, decoupling per-update cost from diffusion step count — the core scalability win and the reason a 106M actor is feasible.
- **Theoretical grounding**: unique-fixed-point AM (finite-time correctness, unlike truncated Langevin/QSM bias), gamma-contraction soft policy iteration with the entropy lower bound, and a trust region proven not to bias the fixed point.
- **erf squashing as more than a trick**: the k-choice cancels the Jacobian log-ratio gradient (Eq. 79-80), simplifies the loss and the entropy bound (to log 2 baseline), gives sub-Gaussian tails vs. tanh's sub-exponential (Prop. E.2), and induces a linear -2X_1 restoring force that is robust to outlier critic gradients (Remark E.3).
- **Broad, careful evaluation**: 63+7 environments, 10 seeds, IQM/bootstrap, on- and off-policy, plus systematic ablations (SDE choice, squashing, trust-region size, diffusion steps, batch repetition) and wall-clock tables.
- Modularity: OU / memoryless-Gaussian-prior extension (App. E.4) reuses all proofs and enables initialization from pretrained Gaussian-prior diffusion/flow policies (offline-to-online).

## Limitations
- **Entropy is only lower-bounded, not exact**: the kinetic-energy surrogate L_ENT can be loose; the MaxEnt objective and temperature tuning operate on a bound, with no guarantee on bound tightness (a possible source of mis-calibrated exploration).
- **Q-score quality is the bottleneck**: the drift regresses onto grad_a Q. Critic error / poor first-order critic accuracy propagates directly into the policy; the trust region is needed precisely because the target shifts. Long-horizon credit assignment is inherited from the (TD-lambda) critic, not addressed by the diffusion machinery.
- **Reward/value hacking surface**: Best-of-N at evaluation explicitly argmaxes the learned Q over N samples; gains there partly reflect exploiting Q, and several headline humanoid wins rely on BoN.
- **NFE at inference**: still a multi-step SDE solve (default 16, up to 128 for hard tasks). Update cost is decoupled from steps, but *inference* and rollout NFE are not — complex humanoid tasks need more steps.
- **Memoryless-reference dependence**: the simulation-free property requires a memoryless reference (Dirac X_0=0 in the main method). The Gaussian-prior/pretraining-compatible case needs a singular OU noise schedule (beta(tau)=c/(1-tau)) and time truncation [0,1-eps], adding hyperparameters and only validated in a limited ablation (AMDP-OU with non-singular schedule).
- **Sensitivity to eps and alpha**: performance is sensitive to the trust-region bound (too large unstable, too small slow) and relies on temperature auto-tuning against a hand-set target entropy.
- **No clear win on some benchmarks**: ManiSkill3 shows parity, not improvement; final humanoid-locomotion return slightly trails the Gaussian REPPO without BoN. Constraint satisfaction beyond box action bounds (handled by squashing) is not addressed.
- The provided algorithm is described by the authors as "not fully optimized" (e.g. always resampling next-state actions), so reported efficiency may understate or be implementation-dependent.

## Possible extension ideas
1. **Tighten or replace the entropy lower bound**: derive a higher-order / Hutchinson-style flow-divergence entropy estimate (as in MFPO/FMER) that remains simulation-free under the reciprocal projection, and study whether tighter entropy improves exploration vs. the kinetic-energy surrogate.
2. **Critic-aware / distributional Q-score**: regress the drift onto a distributional or ensemble-uncertainty-weighted Q-score, downweighting high-variance critic gradients (could subsume the trust region with a per-state adaptive eps); investigate whether this removes the BoN dependence.
3. **Adaptive / learned diffusion-step schedule**: since update cost is step-independent but inference cost is not, learn a per-state NFE or distill AMDP into a one/few-step (consistency or mean-flow) actor for deployment while keeping multi-step training-time expressivity.
4. **Full offline-to-online via the OU memoryless schedule**: empirically validate App. E.4 by pretraining a Gaussian-prior diffusion/flow policy on offline data and fine-tuning online with AMDP, comparing against QAM and IQL/Diff-QL offline-to-online pipelines.
5. **Trust region in action/path-distribution space**: replace the L2-on-drift constraint with an estimated KL between consecutive policy path measures (the paper uses a drift-deviation proxy); analyze whether a true KL trust region better controls the on-policy distribution shift that sinks DIME.

## Questions to ask after reading
- How loose is the kinetic-energy entropy lower bound in practice, and does its looseness systematically bias the auto-tuned temperature / exploration?
- The drift target is the *terminal-action* Q-score broadcast to all intermediate tau via the reciprocal bridge — does this credit-assignment-free target degrade for highly multi-modal Q-landscapes, and how does it compare to per-tau adjoint states (the OU case keeps an exponential-in-tau adjoint)?
- How robust is the erf k-cancellation when sigma(tau) is a learned or non-geometric schedule, and does the linear -2X_1 restoring force ever over-regularize genuinely bang-bang optimal policies?
- Is the trust-region-on-drift constraint a faithful surrogate for a policy-distribution KL, and could it be replaced by something with stronger monotonic-improvement guarantees?
- Why does AMDP win big on HumanoidBench but only tie on ManiSkill3 — is the advantage about action dimensionality, multi-modality, or critic-gradient signal quality?
- How much of the humanoid-locomotion gain comes from Best-of-N exploitation of Q vs. genuinely better policy modeling, and does BoN risk reward hacking as the critic gets sharper?
- Does the simulation-free reciprocal sampling break down with the singular OU schedule near tau=1 (where C_tau and bridge variance blow up), and how sensitive is offline-to-online to the truncation eps?

## Notes on parseability
- All core equations (4, 6, 7-9, 11, 13-17, 18-19, 42-44, 47-48, 50-59, 60-69, 71-81) were recoverable despite heavy noise; subscripts/superscripts (e.g. grad_x (1/alpha) Q^pi, Pi^0_{tau|1}, sigma-bar^2) were reconstructed from context.
- Figures 1-6 and Tables 1-2 are badly mangled (broken table cells, interleaved axis labels). Quantitative figure values (exact IQM numbers/curves) are NOT reliably readable; results above are taken from the narrative text, which is consistent. Table 1 runtime numbers (e.g. AMDP update ~404 ms at 16 steps vs. reverse-KL ~71659 ms at 128 steps; REPPO ~83 ms) are partially legible and corroborate the "~10% overhead, reverse-KL 72-80x slower" claims, but individual cell alignment is uncertain.
- The arXiv identifier and date are reconstructed from a reversed PDF watermark and were not confirmable via web search (paper appears not yet indexed) — verify "arXiv:2606.22630" before citing.
