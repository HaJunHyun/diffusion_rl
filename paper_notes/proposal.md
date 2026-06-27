# Proposal — Gradient-Free *and* Determinant-Free MaxEnt Diffusion RL: AMDP's SDE+Adjoint → Flow+Tilt-Matching

*Our story, plainly. Notation: state `s`, action `a∈(-1,1)^d`, squash `a=f(x)=erf(k x)`, latent `x`,
temperature `α`, soft action-value `Q`, flow time `t∈[0,1]`, tilt level `β∈[0,1]`, base `Z_0∼N(0,σ_0²I)`.*

---

## 0. The story in one paragraph
**AMDP** is the most recent scalable MaxEnt diffusion-RL method: it samples the Boltzmann policy
`π*(a|s) ∝ e^{Q(s,a)/α}` by running a **controlled SDE** and learning its drift by **adjoint matching**,
whose regression target contains the critic action-gradient **∇ₐQ**. Two things make AMDP cheap: it never
needs `∇ₐ`-of-the-policy-density (it uses an **analytic** path-ELBO for the entropy — no path-measure
determinant), but it *does* need **∇ₐQ**. **We keep AMDP's MaxEnt RL — same critic, replay, target nets,
temperature — and make the actor a deterministic FLOW learned by value-only Tilt Matching.** The design
rule is **use only value-based (tilt-matching) estimators — no derivative estimators anywhere:** we remove
`∇ₐQ` (the actor uses `Q` values), *and* we keep the critic determinant-free by getting the MaxEnt soft
value from **thermodynamic integration** over the tilt path (Q values + a closed-form constant), never from
the flow's log-density (which would need a Hutchinson trace `∇·v` — trading one derivative for another).
Net: **AMDP, minus every derivative estimator.**

---

## 1. Problem
MaxEnt RL with an expressive policy: the optimal policy is the Boltzmann `π*∝e^{Q/α}`, so policy
improvement = *sample* it. AMDP does this with a controlled SDE + adjoint matching, which needs `∇ₐQ`.
We want the **same** target with **no derivative estimator at all** — no `∇ₐQ`, no density determinant/
divergence — and **no backprop through the denoising chain**.

---

## 2. The change: SDE → flow, adjoint → tilt matching

| | AMDP (baseline) | Ours (TM-flow) |
|---|---|---|
| actor | controlled SDE `dX=σ(t)u\,dt+σ(t)dB`, `X_0=0` | **flow ODE** `dZ=v_θ(Z,s,t,β)\,dt`, `Z_0∼N(0,σ_0²I)` |
| stochasticity | injected Brownian noise `dB` | **only the random `Z_0`** (no noise during sampling) |
| action | `a=erf(kX_1)` | `a=erf(kZ_1)` (same squash) |
| actor learning | adjoint matching onto `σ(t)\tfrac1α∇_{X_1}Q` | **tilt matching**: regress `v_θ` onto a covariance target |
| derivative est. used | **∇ₐQ** | **none** (Q values only) |
| chain backprop | no | no |
| soft value / entropy | analytic path-ELBO `−E∫½‖u‖²+d\log2` (determinant-free) | **value-only TI** `∫₀¹E_{ρ_β}[Q]dβ+αd\log2` (determinant-free) |

Everything else (replay buffer, distributional CrossQ critic, target nets, α, env, eval) is AMDP's.

---

## 3. The method, exactly
1. **Flow actor.** `Z_0∼N(0,σ_0²I)`; integrate `dZ/dt=v_θ(Z,s,t,β)` (Euler) to `Z_1`; `a=erf(kZ_1)`.
   The deployed policy is `β=1`. `β` indexes the *tilt level* (distinct from flow time `t`).
2. **Target = a tilt of the reference.** With matched `σ_0,k` (§4.1) the `β=0` flow outputs the **uniform**
   action (max-entropy reference). The tilted endpoint law is `ρ_β(x|s) ∝ ρ_ref(x)\,e^{βR(s,x)}`,
   `R(s,x)=Q(s,f(x))/α + d\log2`. At `β=1`, `a=f(Z_1)∼π*∝e^{Q/α}`.
3. **Actor update (value-only tilt matching).** Per state, sample **K endpoints (actions)** from the current
   flow, score with `Q` (values only), form the **per-state advantage** `A(s,a)=Q(s,a)−V(s)` (`V(s)`=mean
   over the K actions; one action + batch-mean baseline gives *no* cross-action signal — §4.3), and integrate
   the covariance ODE (§5) over a `β`-sweep `0→1`, with the trust region (§4.3) + the `β=0` boundary (§4.2).
   Potential is `R=A/α` — **not** `Q/α−logπ` (that needs `logπ`, a derivative, and is unstable). No `∇ₐQ`,
   no chain backprop.
4. **Critic (MaxEnt soft backup, derivative-free).** Soft value by **thermodynamic integration over the tilt
   path**, value-only, no divergence/determinant. **In the bootstrap use the log-volume-free form**
   `V(s')=∫₀¹ E_{a'∼ρ_β}[Q(s',a')]\,dβ` (the standard soft-max / LogMeanExp backup). The `+αd\log2`
   log-volume term of the *full* soft value is a state-independent constant that **accumulates
   `≈αd\log2/(1−γ)` over the bootstrap and saturates the categorical critic** (found in the port) — and it is
   policy-irrelevant (a constant `Q`-shift), so we drop it. Target = **two-hot of** `target_q=r+γ(1−d)V(s')`
   on the critic's atoms; cross-entropy loss.

**Nesting** (how the pieces sit): `for each RL step → one tilt-matching actor update → a β-sweep (small δβ
steps) toward e^{Q/α} → per β, the flow ODE over t`. AMDP has the outer loop and the per-step ODE over its
diffusion-time, but **no inner β-sweep** — its control aims at the Boltzmann directly; gradualness is purely
*across* steps (the trust region). Ours is gradual *both* across steps (TR) and within (the β-sweep, which
is intrinsic to TM: the covariance ODE is *defined along β*).

---

## 4. Where to focus when changing SDE→flow + applying tilt matching (every detail)

**4.0 Why the net is β-conditioned (and why that's required, not vestigial).** TM's offline sampler does
*not* condition the net on the tilt level — it refines one `t`-only net as `a` advances. We **do** condition
on `β`, because the **value-only TI critic needs samples from `ρ_β` at a whole β-grid**, every critic step.
A β-conditioned net delivers any `ρ_β` directly. The only β-free alternative for the soft value is the
flow's CNF log-density — which needs a derivative estimator (§4.4). So under "no derivative estimators,"
β-conditioning is the price, and it earns its keep.

**4.1 Reference/squash matching.** Set `σ_0 = σ̄₁ = sqrt(∫_0^1σ²)` and `k = 1/(√2·σ_0)`. Then
`erf(k·N(0,σ_0²)) = Uniform(-1,1)`, so the `β=0` flow is the uniform (Shannon-MaxEnt) reference, and
`log|det J_f| − log ρ_ref = d\log2` **pointwise** (verified). ⇒ tilt `R=Q/α + d\log2`; the constant drops
in the actor (baseline) and is the closed-form `αd\log2` added once in the TI soft value.

**4.2 The `β=0` boundary is NOT zero velocity — and it doubles as a stabilizer.** With independent CFM
(`x_0,x_1∼ρ_ref` at β=0) the correct velocity is `c(t)z`, `c(t)=(2t−1)/((1−t)²+t²)` — *not* 0. It anchors
the uniform reference **and** keeps the velocity field contracting/stable (dropping it lets the ODE rollout
run away — observed: β-free + no-boundary blew up immediately). **Keep** the `β=0` boundary loss.

**4.3 Actor: tilt step + the AMDP trust region, justified.**
- Covariance target is first-order in `δβ`, so use a **fine β-grid** (δβ≈0.05–0.1); coarse overshoots.
- **Trust region (the load-bearing AMDP piece).** AMDP's `½‖u−u_old‖²≤ε` is exactly the **Girsanov
  trajectory-KL** between consecutive SDE policies. The flow analog: a flow has a natural SDE realization
  (interpolant `σ_t`, TM Eq. 31/83), and its trajectory-KL is a **`t`-weighted velocity-L2**
  `L_TR=E_{t,I_t}[w_t·½‖v_θ−v_old‖²]`, `w_t=2t/(1−t)` (linear interpolant; clipped near `t→1`). This **=
  KL(π_new‖π_old)** by data-processing, value-only, no derivative. Dual `λ` with `λ` **capped** (≤~20, not
  1e4) so it damps without freezing; **grad-clip** the actor. (Unweighted `w_t≡1` under/over-constrains and
  was the residual blow-up source; the `w_t` weight fixes it.)

**4.4 Critic/entropy: stay derivative-free — use thermodynamic integration, NOT the CNF density.**
SDE→flow removes AMDP's analytic path-ELBO entropy, so the soft backup needs a new source. Two routes; the
choice is forced by "no derivative estimators":
- (i) the flow's exact `logπ` via the instantaneous divergence — but this needs a **Hutchinson trace of
  `∂v/∂z`, a derivative estimator** (it just moves the derivative from the actor's `∇ₐQ` to the critic's
  `∇·v`), *and* it is empirically unstable (the `logπ`-boundary feedback blew up; critic loss in the
  hundreds);
- (ii) **thermodynamic integration** `V=∫E_{ρ_β}[Q]dβ+αd\log2` — **value-only**, no derivative, and
  empirically clean (critic loss `<1`).
We take **(ii)**. It mirrors AMDP, which stays determinant-free via its analytic entropy; TI is the
value-only analog, riding the same β-path tilt matching already builds. *(Verified against the TM paper: it
computes no partition function and uses no TI in its experiments — but TI uses only TM's value machinery, so
it is "within tilt matching." This reverses an earlier draft that wrongly preferred the CNF route.)*
Cost: `|grid|×K` flow samples per critic step — the price of being derivative-free; the issue-B study
showed TI is accurate with ≥17 β-points and ~256 samples even at `d=38`.

**4.5 Stochasticity source.** All exploration randomness comes from `Z_0∼N(0,σ_0²)`. Do **not** inject
Brownian noise during sampling — that was the SDE's mechanism, not the flow's.

**4.6 What we lose / keep vs AMDP.** AMDP's entropy is an analytic *lower bound* (path-ELBO); ours (TI) is
an unbiased estimate of the *exact* soft value, and both are determinant-free. We trade AMDP's `∇ₐQ` for a
`|grid|×K` value-only quadrature — gradient-free, at a sampling cost.

**4.7 The exploration limit ⇒ warm-start (the honest scope).** Value-only improvement can only *reweight
actions it has sampled*; it has **no directional signal into unsampled regions**. `∇ₐQ` (which we removed)
*does* — it reads the critic's local slope. So on **hard-exploration** tasks a *broad* policy never samples
discriminating actions ⇒ `Q(s,a)≈V(s)` ⇒ the per-state advantage `A→0` ⇒ no tilt signal (observed directly:
on cartpole-swingup `adv≈0.01 and decreasing`, return stuck). This is the genuine cost of dropping `∇ₐQ`,
and it means **from-scratch** value-only is dubious on hard tasks. **Resolution: warm-start.** Distill a
trained **AMDP actor** (the checkpointed seed) into the flow, *then* value-only tilt-matching fine-tunes —
from a good init the policy sits near discriminating actions so `A>0`. This reframes the contribution as
**"distill once, then robust gradient-free fine-tuning"** (offline→online), which is honest and still
valuable (the pitch is robustness to critic roughness in fine-tuning, where `∇ₐQ` is fragile — §6).

---

## 5. Math (compact, verified)
- **Tilt / matched constant.** `π*∝e^{Q/α}` (uniform ref) ⇒ latent `ρ*(x)∝ρ_ref(x)e^{R(s,x)}`,
  `R=Q/α+log|det J_f|−log ρ_ref = Q/α + d\log2` (matched erf). ✓
- **Tilt-matching velocity** (TM Eq. 12): `∂_β b_{t,β}(z)=\mathrm{Cov}_β(\dot I_t, R\,|\,I_t=z)`,
  `I_t=(1−t)x_0+t x_1`, `\dot I_t=x_1−x_0`. First-order step (TM ITM, Eq. 22):
  `T=b_{t,β}+δβ(R−\bar R)(\dot I_t−b_{t,β})`. **Value-only.**
- **Soft value (TI, derivative-free):** full `V_Q(s)=α∫₀¹E_{ρ_β}[R]dβ = ∫₀¹E_{ρ_β}[Q]dβ + αd\log2 =
  α log∫e^{Q/α}`. **Bootstrap uses the log-vol-free `∫₀¹E_{ρ_β}[Q]dβ`** (soft-max backup): the `αd\log2`
  accumulates `≈αd\log2/(1−γ)`, saturates the categorical critic, and is a policy-irrelevant `Q`-shift. ✓
- **Trust region (Girsanov path-KL of the flow's SDE realization):**
  `KL(π_new‖π_old) ≤ E∫½‖f−f_old‖²/σ_t² dt = E_t[w_t·½‖v_θ−v_old‖²]`, `w_t=2t/(1−t)` (linear interp.). ✓
- **Doob-h / SOC tie (TM Eq. 31):** `b_{t,β}=b_{t,0}+(σ_t²/2)∇v_{t,β}`, `v_{t,β}=log E[e^{βR}|I_t]` —
  the log-partition lives in the velocity; adjoint matching and tilt matching estimate the *same* control,
  gradient vs values.

---

## 6. Experiments / status
- **Phase 0 (toy gate):** value-only TM flow reaches the Boltzmann target; `∇ₐQ`-vs-value robustness
  confirmed. **issue-B:** TI accurate to `d=38` with ≥17 β-points (flow-fit, not the estimator, was the
  Phase-0 error). ✓
- **Phase 1:** β-conditioned flow + ODE sampler + matched-erf + `β=0` boundary + CFM distillation. ✓
- **Phase 2 (cartpole, standalone):** the **derivative-free** design — TI critic + per-state-adv `R` actor +
  `w_t`-TR + grad-clip + cap-λ — runs end-to-end and is **stable** with a **clean critic**. The CNF-density
  and β-free variants were tried and **rejected** (need a derivative and/or diverge).
- **Distributional-critic port (stage 1) — two real bugs found & fixed** (the scalar critic had hidden both,
  and both transfer to the DIME port): (1) the **`αd\log2` inflation constant** accumulates and saturates the
  categorical atoms → **drop it in the bootstrap** (§4.4); (2) **single-action / batch-mean baseline gives no
  cross-action signal** → **K actions/state + per-state advantage** (§3.3).
- **The key limitation (honest):** on the *discriminating* task cartpole-**swingup**, value-only stalled
  (`adv≈0.01`, return ~170) — **and a pathwise/gradient warm-start in the same toy also stalled**, so the
  **standalone vehicle** (minimal categorical critic + weak exploration + 50k steps) is too weak to test
  actor viability on hard tasks. ⇒ value-only is **exploration-limited** (§4.7); the verdict must come from a
  validated harness.
- **Now (pivot → DIME port):** put the frozen design into **DIME** (validated — AMDP learns swingup/dog-run):
  reuse DIME's distributional CrossQ critic + replay + env + eval; swap the actor to the flow + tilt-matching;
  swap the critic *target* to the TI two-hot. **Warm-start** by distilling the AMDP checkpoint → flow, then
  value-only fine-tune.
- **Then:** **AMDP vs AMDP-minus-∇ₐQ** on dog-run + a **critic-noise robustness** study (the core claim:
  value-only fine-tuning is robust to critic roughness where `∇ₐQ` is not).

---

## 7. Related work (honest delta)
- **AMDP** — the method we make derivative-free (SDE + adjoint matching; needs `∇ₐQ`). Direct baseline.
- **DIME / TruDi** — reverse-KL / pathwise (backprop through the chain).
- **DPMD / SDAC / QVPO** — value-only diffusion RL via *reweighted score matching* (single reweight, score
  space). Ours differs by being **flow + tilt-matching annealed sampling + value-only TI soft backup**,
  framed as the adjoint-free, determinant-free version of AMDP.
- **QGPO / IDQL / SfBC** — *offline* energy-guided / behavior-reweighting (need a dataset); different regime.
- **Tilt Matching** (Potaptchik et al.) — the value-only flow estimator we import (and extend with TI to get
  the RL soft value). **MPO / AWR / AWAC** — the weighted-improvement lineage.

*Status: actor/tilt math verified faithful to TM; soft value = derivative-free TI (reversing an earlier CNF
draft, per the no-derivative-estimator principle); β-conditioning required for TI. Derivative-free design
validated end-to-end on cartpole (stable, clean critic); distributional critic + AMDP head-to-head next.*
