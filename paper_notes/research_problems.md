# Research Problems in Diffusion RL

Ten paper-grounded research problems derived from the three uploaded papers (QAM, AMDP,
TruDi) and the gaps in `comparison.md` / `related_work.md`. Each is tagged with the
high-value category (A–H from the project brief) it belongs to. A ranked summary is at the
bottom.

Throughout: **QAM** = Q-Learning with Adjoint Matching; **AMDP** = Scalable MaxEnt diffusion
policy via reciprocal adjoint matching; **TruDi** = Trust-Region Diffusion Policies.

---

## Problem 1: A common testbed comparing adjoint-matching vs trajectory-KL diffusion-policy optimization
*(Category: cross-cutting / methodology)*

### Motivation
The three papers solve essentially the same optimization problem (push an expressive
diffusion policy toward an exponentially-tilted `exp(Q)`-target without BPTT pathologies) but
report on **disjoint benchmarks** (OGBench vs MuJoCo-Playground/DMC vs IsaacLab/Humanoid).
There is no apples-to-apples evidence on *which mechanism wins where*, or whether the wins
come from the optimizer, the critic, or the benchmark.

### Gap in existing papers
`comparison.md` shows the evaluation ecosystems never overlap. QAM ablates only against its
own BAM/BPTT variant; AMDP compares to DIME/QSM on DMC; TruDi compares to REPPO/DPPO/FPO on
IsaacLab. None implements another paper's *policy-update rule* under a shared critic.

### Proposed direction
Build one codebase with a shared distributional critic and three swappable policy-update
heads: (i) QAM lean-adjoint extraction (`π_β·exp(τQ)`), (ii) AMDP reciprocal adjoint matching
(`exp(Q/α)`), (iii) TruDi trajectory-KL + pathwise gradient. Run all three on a small
cross-section of OGBench (offline), DMC (online off-policy), and a parallel-sim suite
(on-policy), holding critic, network, and budget fixed.

### Why diffusion is relevant
The object being optimized is the denoising drift/score field in every case; the comparison is
exactly about *how to move that field* under a value signal.

### Why RL is relevant
All three heads are policy-improvement operators against a learned `Q`; the experiment
isolates the policy-improvement step from value learning.

### Minimal experiment
- environment: OGBench antmaze-large + cube-double (offline); DMC humanoid-run (online).
- dataset: OGBench standard datasets; DMC from-scratch online.
- model: identical flow/diffusion actor (T=8) + HL-Gauss ensemble critic.
- baseline: each head is the others' baseline; plus FQL and REPPO as external anchors.
- metric: IQM return/success with bootstrap CIs; wall-clock; multimodality (behavior entropy).
- expected observation: adjoint heads dominate offline/coverage-limited tasks; trajectory-KL
  dominates on-policy; critic-gradient quality predicts the ranking.

### Risks
Faithfully reimplementing three methods is engineering-heavy; subtle hyperparameters can
confound the comparison; "no clear winner" is a plausible (still publishable) outcome.

### Difficulty
medium–hard (mostly engineering + careful experimental hygiene).

### Research potential
high — a credible head-to-head + open testbed is high-value to the subfield and is the natural
enabling substrate for Problems 2–7.

---

## Problem 2: Few-step diffusion policies that keep the adjoint-matching / trust-region training objective
*(Category: A — reducing inference cost)*

### Motivation
All three papers pay multi-step inference NFE (TruDi 8, AMDP 16–128, QAM T=10) and *all three
name few-step sampling as future work*. AMDP decouples *training* cost from step count but not
*inference*; QAM's 1-step distillation (QAM-FQL) trades away expressivity.

### Gap in existing papers
Fast samplers (consistency, rectified flow, shortcut models — `related_work.md`) have not been
trained *under* an SOC/adjoint-matching or trajectory-KL RL objective. QAM-FQL distills
post-hoc and loses multimodality; nobody has a 1–2 step policy that is *natively* trained by
adjoint matching / trajectory trust region.

### Proposed direction
Parameterize the actor as a consistency or shortcut (step-conditioned) model and train it
directly with (a) the QAM lean-adjoint loss, or (b) the AMDP reciprocal loss, or (c) the TruDi
trajectory-KL — adapting each derivation to the few-step kernel. For AMDP this is especially
natural: its target (a stored Q-score) is step-count-agnostic.

### Why diffusion is relevant
The whole question is whether the multi-step expressivity that justifies diffusion can be
preserved at 1–2 NFE under an RL objective.

### Why RL is relevant
Real-time/parallel control (TruDi's regime) is bottlenecked by per-action NFE; cheaper
sampling directly increases environment throughput and deployability.

### Minimal experiment
- environment: OGBench cube-double (multimodal, QAM regime) + DMC humanoid (AMDP regime).
- dataset/model: same critic as QAM/AMDP; actor = consistency vs shortcut vs baseline T=10.
- baseline: QAM-EDIT, QAM-FQL (post-hoc distill), full multi-step AMDP.
- metric: return vs **NFE**, behavior entropy (mode retention), wall-clock per action.
- expected observation: native few-step training retains more multimodality/return at NFE≤2
  than post-hoc distillation, at a fraction of inference cost.

### Risks
Few-step kernels may not admit a clean adjoint/trajectory-KL derivation (the memoryless-SDE
assumption in QAM/AMDP may break); 1-step may simply cap expressivity regardless of training.

### Difficulty
medium.

### Research potential
high — directly removes the most-cited limitation shared by all three, with a clean NFE-vs-
return story.

---

## Problem 3: Uncertainty-aware, robust critic gradients for adjoint-matching policies
*(Categories: E — better guidance; F — OOD actions)*

### Motivation
Every method regresses the policy drift onto `∇_aQ`. QAM explicitly flags that an
**ill-conditioned critic destabilizes optimization** and mitigates with *blunt element-wise
gradient clipping*; AMDP needs its trust region precisely because the Q-score target shifts;
both name Q-score quality as the bottleneck.

### Gap in existing papers
The adjoint **boundary condition** `g̃_1 = −τ∇_{a_1}Q` (QAM) / the **drift target**
`∇_aQ/α` (AMDP) uses the *raw* critic gradient with no uncertainty weighting. Pessimism is
applied to the *value* (ensemble mean − ρ·std) but not to the *gradient*.

### Proposed direction
Replace the raw gradient at the adjoint boundary with an **uncertainty-aware** one:
(i) downweight per-dimension by critic-ensemble gradient disagreement; (ii) Fisher / natural-
gradient preconditioning of `∇_aQ`; (iii) a trust-region clip on the *gradient* (not the
parameter). This makes the adjoint signal degrade gracefully on OOD/noisy actions instead of
injecting large spurious drifts.

### Why diffusion is relevant
The adjoint propagates this boundary gradient backward through the (frozen-`f_β`) denoising
chain; corrupting it at `a_1` contaminates every step, so robustifying it is leveraged across
the whole trajectory.

### Why RL is relevant
OOD-action overestimation is *the* offline-RL failure mode; QAM already uses pessimistic value
targets, so extending pessimism to the gradient is a principled RL fix.

### Minimal experiment
- environment: OGBench **noisy** datasets (cube-triple-noisy, where all baselines except BAM
  collapse) + stitch navigation.
- model: QAM-EDIT + ensemble-disagreement-weighted adjoint boundary.
- baseline: vanilla QAM-EDIT (element-wise grad clip), QAM with no clip.
- metric: success on corrupted data; sensitivity of return to critic noise injected on purpose.
- expected observation: gradient-uncertainty weighting matches or beats grad-clipping and is
  far less sensitive to deliberate critic corruption; possibly removes the need to tune ρ.

### Risks
Ensemble-gradient disagreement is itself noisy in high-dim; natural-gradient preconditioning
adds compute; could merely recover what grad-clipping already buys.

### Difficulty
medium.

### Research potential
high — a small, well-motivated mechanism that addresses a limitation *the authors themselves
flag*, with a clean robustness ablation.

---

## Problem 4: Adaptive, state-conditioned temperature / trust-region radius
*(Category: cross-cutting; relates to E)*

### Motivation
The single most sensitive knob in QAM is the temperature `τ` (per-domain sweep required); AMDP
auto-tunes `α` only against a *hand-set target entropy*; TruDi's trust-region `ϵ` works only in
a moderate band [0.1, 0.4]. All three carry hidden per-task tuning.

### Gap in existing papers
The tilt strength / constraint radius is global (or tuned to a fixed target), ignoring that the
right amount of constraint should depend on **local data coverage / critic confidence**.

### Proposed direction
Learn `τ(s)` (or `α(s)`, `ϵ(s)`) as a **dual variable enforcing a target per-state divergence**
(QAM: target KL-to-behavior; TruDi: target trajectory-KL), or condition it on critic-ensemble
disagreement so the policy stays close to data where the critic is uncertain and exploits where
it is confident.

### Why diffusion is relevant
The temperature multiplies the Q-score/adjoint that shapes the drift; making it state-adaptive
locally re-weights how hard the denoising field chases value.

### Why RL is relevant
This is exactly automatic exploration–exploitation / conservatism control, the central tuning
problem in offline and MaxEnt RL.

### Minimal experiment
- environment: the full OGBench 50-task suite QAM tunes `τ` per-domain on.
- model: QAM + dual `τ(s)` enforcing a fixed target KL.
- baseline: best per-domain constant `τ` (QAM as published); single global `τ`.
- metric: aggregated score with **one** hyperparameter setting across all domains.
- expected observation: adaptive `τ(s)` matches per-domain-tuned QAM without the sweep.

### Risks
Dual variables add instability; a single well-chosen global `τ` may already be "good enough,"
shrinking the contribution.

### Difficulty
easy–medium (a strong, low-risk first project / warm-up).

### Research potential
medium–high — practically valuable (removes tuning) but conceptually incremental.

---

## Problem 5: Breaking the `π_β·exp(Q)` support ceiling for offline diffusion RL
*(Category: F — dataset quality / OOD actions)*

### Motivation
QAM *provably* converges only to `π_β·exp(τQ)`, so optimal actions with near-zero behavior
probability are unreachable — the concrete cause of puzzle-4x4 ≈ 0 without 10× data. The
Wasserstein variants (QAM-FQL/EDIT) are **post-hoc heuristics** bolted on as a second policy.

### Gap in existing papers
The support relaxation lives *outside* the adjoint-matching objective (a separate edit/1-step
policy whose BC term upper-bounds `W_2`). No method *natively* adjoint-matches against a
**support-expanded** target.

### Proposed direction
Move the geometric (Wasserstein) relaxation *inside* the SOC objective: (i) adjoint-match
against a **widened behavior prior** `f_β'` (e.g., behavior flow trained with noise injection
or a learned support-expansion model), or (ii) replace the KL constraint with a learned
**task-aware action metric** `d(a, ã)` so "closeness to data" is measured where it matters, or
(iii) use a mixture prior that adds exploratory mass in critic-confident-but-low-data regions.

### Why diffusion is relevant
The behavior prior *is* a generative model; widening its support is a generative-modeling
operation (noise injection, support estimation) that plugs straight into the adjoint boundary.

### Why RL is relevant
Support mismatch is the fundamental ceiling of behavior-constrained offline RL; pushing past it
*safely* (without OOD overestimation) is the core offline-RL tension.

### Minimal experiment
- environment: OGBench puzzle-4x4 (QAM = 0) and cube-quadruple, on the *standard* (not 10×)
  datasets.
- model: QAM with a support-expanded prior + the robust adjoint from Problem 3.
- baseline: QAM, QAM-EDIT, QAM-FQL on the same data budget.
- metric: success on the hardest, lowest-coverage tasks at standard data size.
- expected observation: native support expansion recovers nonzero success where pure QAM fails,
  without collapsing on well-covered tasks.

### Risks
Expanding support re-opens the OOD-overestimation door (the very thing behavior constraints
prevent); needs tight coupling with pessimism; theoretical guarantee may be lost.

### Difficulty
hard.

### Research potential
high — addresses a *fundamental, named* ceiling of the best offline method, with a crisp
"solves a task QAM scores 0 on" headline.

---

## Problem 6: A unified offline-to-online diffusion-RL pipeline (QAM → MaxEnt adjoint matching)
*(Category: C — offline-to-online improvement)*

### Motivation
Offline-strong methods are often online-weak. QAM does offline-to-online but with a behavior-KL
that may over-constrain once online data arrives; AMDP's OU-schedule offline-to-online
extension (App. E.4) is *unvalidated*; TruDi lists offline-to-online as future work.

### Gap in existing papers
There is no method that **pretrains offline with a behavior constraint and then smoothly
relaxes to online MaxEnt** within the *same* adjoint-matching machinery. QAM keeps the behavior
constraint online; AMDP/TruDi can't start from offline data cleanly.

### Proposed direction
A two-phase adjoint-matching pipeline: phase 1 = QAM offline (`π_β·exp(τQ)`); phase 2 = AMDP-OU
online MaxEnt (`exp(Q/α)`), initialized from the offline flow via AMDP's Gaussian-prior OU
schedule, with a *scheduled relaxation* of the behavior constraint (anneal `τ`-tilt → entropy).
Study collapse/forgetting at the switch.

### Why diffusion is relevant
The OU/memoryless-schedule machinery (AMDP App. E.4) is the bridge that lets one diffusion
policy carry over from offline behavior cloning to online improvement.

### Why RL is relevant
Safe online fine-tuning without value collapse or loss of multimodality is the central
offline-to-online problem.

### Minimal experiment
- environment: OGBench offline-to-online suite (the one QAM reports curves on).
- model: QAM offline → AMDP-OU online with annealed constraint.
- baseline: QAM-EDIT offline-to-online (published), RLPD, plain online AMDP from scratch.
- metric: online sample-efficiency curves; drop/spike at the offline→online switch.
- expected observation: scheduled relaxation gives faster, more stable online improvement than
  a fixed behavior constraint, without an initial performance crash.

### Risks
The OU schedule is singular near τ=1 and lightly tested; the switch may destabilize the critic;
benefit over QAM-EDIT may be modest.

### Difficulty
medium–hard.

### Research potential
high — unifies two of the three papers into one practically important pipeline.

---

## Problem 7: Tighter, measurable entropy / trust-region surrogates for diffusion policies
*(Category: H — theory)*

### Motivation
AMDP's entropy is only a **kinetic-energy lower bound**; TruDi's trust region is a **loose DPI
upper bound** (gap = the conditional KL over denoising latents, Eq. 29). Both are justified
empirically; neither is measured online.

### Gap in existing papers
Nobody quantifies how loose these bounds are in practice, nor whether the realized
marginal-action KL ever exceeds `ϵ` while the surrogate is satisfied. The surrogates are used
as if tight.

### Proposed direction
(i) Derive a **near-tight trajectory KL** by learning the reverse-conditional to align with the
noising conditional (shrinking the Eq. 29 gap), giving a two-sided bound on the marginal KL;
(ii) replace AMDP's kinetic-energy entropy with a **Hutchinson flow-divergence** estimator that
stays simulation-free under the reciprocal projection; (iii) ship an online **tightness
diagnostic** (estimated conditional-KL gap, bound–truth ratio).

### Why diffusion is relevant
Both intractabilities (entropy, likelihood KL) come specifically from marginalizing the
denoising chain; the fix lives in the chain's factorization.

### Why RL is relevant
A trustworthy trust region is what guarantees monotonic-ish improvement; a calibrated entropy is
what makes MaxEnt temperature tuning meaningful.

### Minimal experiment
- environment: TruDi's DMC + Humanoid suite; AMDP's DMC.
- model: instrument TruDi to estimate the conditional-KL gap and realized marginal KL per
  update; add the learned reverse-conditional; swap AMDP entropy for Hutchinson estimate.
- baseline: published TruDi/AMDP bounds.
- metric: bound vs realized KL/entropy; return at matched nominal `ϵ`; constraint-violation rate.
- expected observation: a measurable, often large, gap; the tighter surrogate enforces the
  intended trust region and stabilizes high-`ϵ` regimes.

### Risks
Tightening may cost tractability/compute; the looseness might turn out empirically harmless,
weakening the payoff (though the *diagnostic* alone is still useful).

### Difficulty
hard (most theoretical).

### Research potential
medium–high — strong for a theory-leaning contribution; high fit to two papers.

---

## Problem 8: Does diffusion-policy multimodality actually help exploration?
*(Category: G — exploration with generative policies)*

### Motivation
TruDi demonstrates multimodality (Behavior Entropy: PushT 0.32, StackCube 0.87 vs Gaussian
REPPO's 0.0) and AMDP/QAM tout multimodal action distributions, but **none isolates whether
multimodality improves *exploration*** (vs merely representing symmetric optima). TruDi's own
PushT entropy (0.32) is far from balanced.

### Gap in existing papers
Multimodality is reported as a *representational* property, not measured as an *exploratory*
advantage; AMDP leans on Best-of-N (exploitation, not exploration), and TruDi's gains might come
from a smoother optimization landscape rather than genuine mode-covering search.

### Proposed direction
Design tasks that *require* mode-covering exploration (multi-goal mazes, bandit-like skill
discovery with deceptive rewards) and compare diffusion policies (TruDi/AMDP) against
Gaussian+entropy (REPPO) on **exploration metrics** (state-space coverage, distinct modes
discovered, time-to-first-success), decoupled from final return.

### Why diffusion is relevant
The hypothesis under test is precisely that the multimodal denoising policy explores
qualitatively differently from a unimodal Gaussian + scalar entropy bonus.

### Why RL is relevant
Exploration is the determinant of success on sparse/deceptive-reward tasks (QAM's regime).

### Minimal experiment
- environment: deceptive-reward / multi-goal maze + a symmetric manipulation task (PushT).
- model: TruDi and AMDP vs REPPO, matched critic and budget.
- baseline: Gaussian + max-entropy; ε-greedy.
- metric: coverage, # modes discovered, time-to-first-reward — *not just* return.
- expected observation: diffusion policies cover more modes / find sparse rewards faster, *or*
  (informative null) multimodality is representational only and doesn't aid exploration.

### Risks
Hard to disentangle exploration from optimization-landscape effects; a clean null result is
likely and must be framed as a contribution.

### Difficulty
medium.

### Research potential
medium–high — answers a question the whole subfield assumes but hasn't tested.

---

## Problem 9: Long-horizon credit assignment for diffusion policies
*(Category: B — long-horizon credit assignment)*

### Motivation
All three methods inherit a **TD/TD-λ critic** for credit assignment; the diffusion machinery
helps only with *action representation*, not horizon. QAM's near-zero scores on the
longest-horizon tasks (puzzle-4x4) plausibly reflect a *value-learning* bottleneck, not policy
extraction (cf. Park et al. 2024: value learning is the offline-RL bottleneck).

### Gap in existing papers
None pairs the strong diffusion *policy extraction* with strong *long-horizon value learning*
(horizon reduction, goal-conditioned / hierarchical value, n-step / λ tuning). The papers
optimize the actor and leave the critic standard.

### Proposed direction
Combine QAM/AMDP policy extraction with horizon-reducing critics (e.g., goal-conditioned
value, hierarchical sub-goal diffusion that generates intermediate goals fed to a low-level
diffusion policy, or temporally-abstract value backups), and test whether *better credit
assignment* — not better extraction — is what unlocks the hardest tasks.

### Why diffusion is relevant
Sub-goal generation is itself a (trajectory-level) diffusion problem; a hierarchy of
diffusion generators (goals → actions) is a natural fit.

### Why RL is relevant
Long-horizon sparse-reward credit assignment is the defining hard problem of the OGBench suite.

### Minimal experiment
- environment: OGBench humanoidmaze-large, puzzle-4x4 (longest horizons).
- model: QAM extraction + horizon-reduction / goal-conditioned critic (ablate critic only).
- baseline: QAM with standard TD critic.
- metric: success on longest-horizon tasks; learning curves vs effective horizon.
- expected observation: critic improvements drive most of the gain on long-horizon tasks,
  quantifying the extraction-vs-value-learning split.

### Risks
Long-horizon value learning is itself a hard open problem — high chance the bottleneck doesn't
fully yield; scope creep into a second research area.

### Difficulty
hard.

### Research potential
high (if it works) — but the riskiest, since it tackles a known-hard problem orthogonal to the
papers' contributions.

---

## Problem 10: Constraint-aware diffusion RL inside the denoising process
*(Category: D — constraint satisfaction)*

### Motivation
None of the three handles **task constraints beyond box action bounds** (AMDP's erf, TruDi's
VP-SDE range, QAM's flow only bound the action box). Safety constraints in robotics are
typically post-hoc (rejection sampling / filtering).

### Gap in existing papers
The SOC formulation of QAM/AMDP has a natural place for a **constraint-as-cost** term, and
TruDi's trajectory framework has room for a **constraint critic** — but neither paper uses it;
constraints are out of scope.

### Proposed direction
Add a learned **cost critic** `C(s,a)` and fold `∇_aC` into the adjoint boundary / drift target
(QAM/AMDP) or into a constrained trajectory objective (TruDi, via a second dual variable), so
constraint satisfaction is shaped *during denoising* rather than enforced by rejection
afterward. Lagrangian dual on the cost budget.

### Why diffusion is relevant
Steering the denoising trajectory away from constraint-violating regions at every step is a
guidance-during-generation problem — diffusion's native strength.

### Why RL is relevant
This is constrained / safe RL (CMDP); the cost critic and dual variable are standard safe-RL
machinery here married to an expressive policy.

### Minimal experiment
- environment: Safety-Gymnasium / constrained DMC (cost-limited locomotion).
- model: AMDP + cost-critic adjoint term + dual on the cost budget.
- baseline: AMDP + post-hoc rejection sampling; Lagrangian-PPO.
- metric: return at a fixed cost budget; constraint-violation rate during training.
- expected observation: in-denoising constraint shaping achieves lower violation at equal
  return than post-hoc filtering, especially as the action dimension grows.

### Risks
Two coupled critics + two duals is fragile; cost-critic gradient quality (cf. Problem 3) is a
new failure surface; rejection sampling may be a strong, simple baseline.

### Difficulty
medium–hard.

### Research potential
medium–high — opens a new (safety) axis with clear robotics relevance, but more applied than
the core-method problems.

---

# Ranked Research Directions

Scores are 1–5 (higher = better). **Composite** is the unweighted sum of the five columns.

| Rank | Problem | Novelty | Feasibility | First-exp. clarity | Expected impact | Fit to papers | Composite |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **P2 — Few-step policy w/ native adjoint/trust-region training** | 3 | 4 | 4 | 5 | 5 | **21** |
| 1 | **P3 — Uncertainty-aware robust critic gradient** | 4 | 4 | 4 | 4 | 5 | **21** |
| 3 | **P5 — Breaking the `π_β·exp(Q)` support ceiling** | 5 | 3 | 3 | 5 | 4 | **20** |
| 4 | P1 — Common adjoint-vs-trajectory-KL testbed | 2 | 3 | 5 | 4 | 5 | 19 |
| 4 | P4 — Adaptive state-conditioned temperature `τ(s)` | 2 | 5 | 5 | 3 | 4 | 19 |
| 4 | P6 — Unified offline-to-online (QAM → AMDP-OU) | 3 | 3 | 4 | 4 | 5 | 19 |
| 7 | P7 — Tighter/measurable entropy & KL surrogates | 4 | 3 | 3 | 3 | 5 | 18 |
| 7 | P8 — Does multimodality help exploration? | 3 | 4 | 4 | 3 | 4 | 18 |
| 9 | P9 — Long-horizon credit assignment | 4 | 2 | 3 | 5 | 3 | 17 |
| 9 | P10 — Constraint-aware diffusion RL | 4 | 3 | 4 | 3 | 3 | 17 |

## Top 3 and why

1. **P3 — Uncertainty-aware robust critic gradient.** Best risk/reward: it targets a
   limitation the authors *explicitly name* (ill-conditioned critic gradients destabilize
   adjoint matching; QAM's fix is blunt clipping), the mechanism is small and self-contained,
   the OGBench *noisy* datasets give a ready-made, decisive benchmark, and it composes with
   almost every other problem (P4, P5, P10 all reuse a robust gradient). Highest fit, low risk,
   clear win condition.

2. **P2 — Few-step policy with native adjoint/trust-region training.** Removes the single
   most-cited shared limitation (multi-step inference NFE) with a crisp **return-vs-NFE** story
   and immediate practical value for parallel/real-time control. AMDP's step-count-agnostic
   target makes the first experiment unusually clean. High impact, high fit, medium risk.

3. **P5 — Breaking the `π_β·exp(Q)` support ceiling.** The most *novel and fundamental* of the
   set — it attacks a ceiling QAM itself proves it cannot pass — with a headline-ready win
   condition (recover nonzero success on puzzle-4x4, which QAM scores 0 on, at standard data).
   Harder and riskier (re-opens OOD overestimation), so it pairs naturally with P3's robust
   gradient as the safety mechanism.

**Suggested execution order:** stand up a minimal version of **P1** (one OGBench + one DMC task,
shared critic, QAM-EDIT reproduced) as the testbed, land **P3** on it as the first novel result,
then escalate to **P2** and **P5**.
