# Diffusion RL Project Memo

## Executive summary
The three uploaded papers (QAM, AMDP, TruDi) are three independent answers to one question:
*how do you optimize an expressive multi-step diffusion/flow policy against a learned value
function without either backpropagating through the denoising chain (unstable, expensive) or
needing the intractable action likelihood?* QAM (offline) and AMDP (online MaxEnt) both import
**adjoint matching** from generative-model fine-tuning, turning the critic's action gradient
`∇_aQ` into a per-denoising-step regression target that needs no BPTT through the optimized
policy. TruDi (massively-parallel on-policy) keeps the pathwise gradient but makes the **trust
region and entropy tractable** by factorizing over the denoising trajectory, yielding a
provable upper bound on the otherwise-intractable marginal-action KL. All three converge to an
exponentially-tilted `exp(Q)`-target, all keep an explicit (distributional/ensemble) critic,
and all name the *same* two open problems: multi-step inference cost (NFE) and the dependence of
the policy update on **critic-gradient quality**. They are evaluated on completely disjoint
benchmarks, so no head-to-head exists. The most promising near-term research lives exactly at
their shared weak points: robustifying the critic gradient, collapsing the diffusion policy to
few-step inference *without* losing the adjoint/trust-region training, and breaking QAM's
fundamental behavior-support ceiling.

## What the uploaded papers collectively suggest
A clear, coherent research program has formed: **the diffusion model is the reactive policy
(not a planner), an explicit critic supplies `∇_aQ`, and the contribution is the mechanism that
makes "move the denoising drift toward `exp(Q)`" stable and tractable in a given RL regime.**
The field has essentially solved the *policy-extraction / optimization* step three different
ways (lean adjoint, reciprocal adjoint, trajectory-KL). What remains conspicuously unsolved,
and is shared across all three: (1) inference is still 8–16+ NFE; (2) everything rides on the
critic's first-order accuracy, which is handled only crudely (value pessimism, blunt gradient
clipping, drift trust regions); (3) the offline behavior-support ceiling; (4) long-horizon
credit assignment is offloaded to a standard TD critic and untouched by the diffusion
machinery; (5) constraints beyond box action bounds are out of scope.

## Most promising research gaps
- **Critic-gradient robustness** — every method regresses onto raw `∇_aQ`; none applies
  *uncertainty-aware* weighting to the gradient (only to the value). (→ P3)
- **Few-step inference under the real training objective** — fast samplers (consistency /
  shortcut / rectified flow) have never been trained *natively* under adjoint matching or a
  trajectory-KL trust region; current speedups (QAM-FQL) distill post-hoc and lose
  multimodality. (→ P2)
- **The `π_β·exp(Q)` support ceiling** — QAM provably cannot reach optimal-but-rare actions;
  its relaxation is a post-hoc second policy, not a native objective. (→ P5)
- **No common testbed** — adjoint-matching vs trajectory-KL have never been compared under a
  shared critic/benchmark. (→ P1)
- **Loose, unmeasured surrogates** — AMDP's entropy lower bound and TruDi's trajectory-KL upper
  bound are used as if tight and never instrumented. (→ P7)
- **Long-horizon value learning** and **safety constraints** are entirely unaddressed. (→ P9, P10)

## Top 3 project ideas

### 1. Uncertainty-aware adjoint matching (robust critic gradients)
- **Core idea:** replace the raw critic gradient at the adjoint boundary
  (`g̃_1 = −τ∇_{a_1}Q` in QAM; the `∇_aQ/α` drift target in AMDP) with an *uncertainty-aware*
  gradient — downweighted per-dimension by critic-ensemble disagreement, or Fisher-
  preconditioned, or trust-region-clipped on the gradient itself.
- **Why interesting:** it directly fixes a failure mode the authors explicitly flag, extends
  the value-pessimism that QAM already uses into *gradient* pessimism, and is a small,
  composable change that strengthens nearly every other direction.
- **MVP experiment:** QAM-EDIT + ensemble-disagreement-weighted boundary on OGBench *noisy*
  datasets (cube-triple-noisy, where all baselines except BAM collapse); ablate against
  element-wise grad-clipping and against deliberately corrupted critics.
- **Expected contribution:** a principled, drop-in robustification of adjoint-matching policy
  optimization with a decisive corrupted-data benchmark; likely removes a tuning knob (ρ).
- **Paper framing:** *"Pessimistic gradients for diffusion policy extraction: uncertainty-aware
  adjoint matching for offline RL."*

### 2. Few-step diffusion policies with native adjoint / trust-region training
- **Core idea:** parameterize the actor as a consistency or step-conditioned (shortcut) model
  and train it *directly* with the QAM lean-adjoint loss / AMDP reciprocal loss / TruDi
  trajectory-KL — not by post-hoc distillation.
- **Why interesting:** removes the most-cited shared limitation (multi-step NFE) and tests
  whether multi-step *expressivity* can survive at 1–2 NFE under an RL objective; AMDP's
  step-count-agnostic target makes this especially natural.
- **MVP experiment:** consistency vs shortcut vs baseline-T=10 actor, same critic, on OGBench
  cube-double (multimodal) and DMC humanoid; plot **return and behavior-entropy vs NFE** and
  wall-clock against QAM-FQL (post-hoc distill).
- **Expected contribution:** a fast diffusion policy that retains more multimodality/return at
  NFE≤2 than post-hoc distillation, enabling real-time / higher-throughput control.
- **Paper framing:** *"Few-step expressive policies for RL: training consistency policies with
  adjoint matching."*

### 3. Breaking the behavior-support ceiling for offline diffusion RL
- **Core idea:** fold the geometric (Wasserstein) relaxation *inside* the adjoint-matching
  objective — adjoint-match against a **support-expanded prior** (noise-injected / learned
  support model) or a learned task-aware action metric — rather than bolting on a second
  edit/1-step policy.
- **Why interesting:** attacks a *fundamental ceiling QAM proves it cannot pass*, with a
  headline-ready win condition; pairs naturally with idea #1 (robust gradient) to control the
  OOD-overestimation risk that support expansion reopens.
- **MVP experiment:** QAM + support-expanded prior + robust adjoint on OGBench puzzle-4x4
  (QAM = 0) and cube-quadruple at *standard* (not 10×) data; require nonzero success without
  regressing on well-covered tasks.
- **Expected contribution:** the first offline diffusion-RL method to natively reach beyond
  `π_β·exp(Q)` support while keeping pessimistic stability.
- **Paper framing:** *"Beyond the behavior prior: support-expanded adjoint matching for
  offline RL."*

## Recommended next step
Stand up a **minimal shared testbed (Problem 1, scoped down)**: one offline task
(OGBench cube-double) + one online task (DMC humanoid), a single HL-Gauss ensemble critic, and a
reproduction of **QAM-EDIT** as the reference actor — ideally starting from the public QAM code
(github.com/ColinQiyangLi/qam). The first novel result to land on it is **Project Idea 1
(uncertainty-aware adjoint matching)**, because it is low-risk, self-contained, reuses QAM's
existing ensemble, and has a ready-made decisive benchmark (the OGBench *noisy* datasets). With
that infrastructure and result in hand, escalate to the few-step actor (Idea 2) and the
support-ceiling work (Idea 3).

*Before building: spot-check the three arXiv IDs flagged in the per-paper notes (QAM
2601.14234 was confirmed; AMDP 2606.22630 and TruDi 2606.15206 were read from noisy/reversed
PDF stamps and were not yet web-indexed at the time of writing).*
