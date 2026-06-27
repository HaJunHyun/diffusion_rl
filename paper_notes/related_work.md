# Related Work — Diffusion / Flow Policies in RL (refreshed 2026-06-25)

Related work for the three uploaded papers, which all tackle **training an expressive
multi-step diffusion/flow policy against a value signal**:
- **QAM** — Q-Learning with Adjoint Matching (Li & Levine, ICLR 2026; arXiv 2601.14234).
- **AMDP** — Scalable MaxEnt RL for Diffusion Policies via Adjoint Matching (Thilges et al., KIT; arXiv 2606.22630).
- **TruDi** — Trust-Region Diffusion Policies for Massively Parallel On-Policy RL (Le et al., ICML 2026; arXiv 2606.15260).

Gathered via web search; well-established arXiv IDs are verified, `[id?]` marks IDs that
should be spot-checked before citing. Format per entry: **Title** (authors, venue) — link —
*idea* — *relation to QAM/AMDP/TruDi*.

---

## 1. Adjoint matching & stochastic optimal control — the engine of QAM & AMDP

- **Adjoint Matching: Fine-tuning Flow/Diffusion via Memoryless SOC** (Domingo-Enrich et al., ICLR 2025) — https://arxiv.org/abs/2409.08861 — Casts reward fine-tuning as SOC; a *memoryless* schedule removes bias and turns the problem into a least-squares regression onto the lean adjoint, avoiding backprop through sampling. — **The core technique QAM and AMDP import into RL** (QAM tilts to π_β·e^{τQ}; AMDP to e^{Q/α}).
- **Adjoint Sampling: Scalable Diffusion Samplers via Adjoint Matching** (Havens et al., ICML 2025) — https://arxiv.org/abs/2504.11713 — On-policy sampler from unnormalized densities via a reciprocal projection + adjoint matching, decoupling gradient steps from energy evals. — The non-RL analogue of QAM's "sample ∝ exp(Q)"; AMDP's reciprocal-adjoint trick comes from here.
- **An Optimal Control Perspective on Diffusion-Based Generative Modeling** (Berner, Richter, Ullrich; TMLR 2024) — https://arxiv.org/abs/2211.01364 — SOC↔diffusion correspondence + HJB; generative modeling as path-space KL minimization. — Theoretical bedrock for treating diffusion-policy learning as SOC.
- **Path Integral Sampler (PIS)** (Zhang & Chen, ICLR 2022) — https://arxiv.org/abs/2111.15141 — Schrödinger-bridge/Föllmer sampler as SOC with terminal cost = target. — Predecessor; terminal-cost-as-target is how QAM/AMDP encode reward into the drift.
- **Denoising Diffusion Samplers (DDS)** (Vargas, Grathwohl, Doucet; ICLR 2023) — https://arxiv.org/abs/2302.13834 — Learn a noising diffusion's time-reversal to sample unnormalized densities. — Same SOC-sampler lineage; matches AMDP's policy-as-reverse-SDE view.
- **iDEM: Iterated Denoising Energy Matching** (Akhound-Sadegh et al., ICML 2024) — https://arxiv.org/abs/2402.06121 — Simulation-free, data-free sampler regressing on energy gradients. — Off-policy precursor that Adjoint Sampling improves on; relevant to matching e^{τQ} without trajectory backprop.
- **Stochastic Interpolants** (Albergo, Boffi, Vanden-Eijnden; JMLR 2025) — https://arxiv.org/abs/2303.08797 — Unifies flows/diffusions/Schrödinger bridges via finite-time interpolants. — Foundation for viewing a flow policy as an interpolant between π_β and the reward-tilted target.

## 2. Diffusion / flow policies in RL — offline

- **Diffusion-QL** (Wang, Hunt, Zhou; ICLR 2023) — https://arxiv.org/abs/2208.06193 — Conditional-diffusion policy trained with BC denoising loss + Q-maximization. — Foundational diffusion actor-critic; the lineage QAM improves (it backprops a Q-term through the chain).
- **IDQL** (Hansen-Estruch et al., 2023) — https://arxiv.org/abs/2304.10573 — IQL recast as actor-critic; extract actor by advantage-reweighting samples from a diffusion behavior model. — Canonical offline baseline; QAM's FAWAC/IFQL-style baselines descend from this.
- **QSM: Q-Score Matching** (Psenka, Escontrela, Abbeel, Ma; ICML 2024) — https://arxiv.org/abs/2312.11752 — Train a diffusion policy by matching its score to ∇_aQ. — Conceptual sibling of QAM/AMDP (both regress the drift onto critic-gradient info); direct baseline.
- **FQL: Flow Q-Learning** (Park, Q. Li, Levine; ICML 2025) — https://arxiv.org/abs/2502.02538 — Expressive flow policy distilled into a one-step actor that maximizes Q with BC regularization. — **QAM's direct predecessor & primary OGBench baseline**; QAM keeps the multi-step policy instead of distilling.
- **SRPO: Score-Regularized Policy Optimization** (Chen et al., ICLR 2024) — https://arxiv.org/abs/2310.07297 — Extract a one-step policy regularized by a diffusion behavior model's score. — Offline diffusion-extraction baseline; another "avoid sampling backprop" route.

## 3. Diffusion / flow policies in RL — online / on-policy / fine-tuning (TruDi & AMDP neighborhood)

- **DIME: Diffusion-Based Maximum Entropy RL** (Celik, Z. Li, … Chalvatzaki, Neumann; ICML 2025) — https://arxiv.org/abs/2502.02316 — Online MaxEnt diffusion RL via a tractable *entropy lower bound*, with policy-iteration convergence. — **The immediate prior art** (same KIT group); AMDP & TruDi's headline diffusion baseline.
- **DPPO: Diffusion Policy Policy Optimization** (Ren et al., ICLR 2025) — https://arxiv.org/abs/2409.00588 — PPO through a two-layer "denoising MDP". — Reference on-policy diffusion fine-tuning; baseline in AMDP & TruDi (which avoid PPO-through-the-chain).
- **FPO: Flow Matching Policy Gradients** (McAllister, Ge, … Kanazawa; 2025) — https://arxiv.org/abs/2507.21053 — PPO-style policy gradient via an advantage-weighted conditional-flow-matching ratio (no exact likelihood). — Direct on-policy flow-RL baseline in AMDP & TruDi.
- **GenPO: Generative Diffusion Models Meet On-Policy RL** (NeurIPS 2025) — https://arxiv.org/abs/2505.18763 — Stable diffusion-policy + PPO in massively parallel GPU sims (IsaacLab), handling intractable log-likelihoods. — **Direct TruDi competitor** (same parallel on-policy setting).
- **A Diffusion Model Framework for MaxEnt RL (DiffSAC/DiffPPO/DiffWPO)** (Sanokowski, Patil, Knoll; AAAI 2026) — https://arxiv.org/abs/2512.02019 — Minimizes a tractable upper bound on the reverse-KL to the optimal *trajectory* distribution. — **Near-simultaneous competitor** to TruDi (also a trajectory-level KL bound) and AMDP's MaxEnt framing.
- **DACER: Diffusion Actor-Critic with Entropy Regulator** (NeurIPS 2024) — https://arxiv.org/abs/2405.15177 — Online diffusion AC estimating policy entropy via a GMM. — Online diffusion-RL alternative to AMDP's entropy lower bound.
- **QVPO: Q-weighted Variational Policy Optimization** (NeurIPS 2024) — https://arxiv.org/abs/2405.16173 — Online diffusion RL via a Q-weighted variational objective. — Importance/weighting-based contrast to QAM/AMDP's adjoint regression.
- **ReinFlow** (NeurIPS 2025) — https://arxiv.org/abs/2505.22094 — Inject learnable noise into a flow ODE → exact likelihoods → stable online fine-tuning at very few (even 1) steps. — Online flow-policy fine-tuning; solves the likelihood problem differently than TruDi's trajectory-KL.
- **DSRL: Steering Diffusion Policies with Latent-Space RL** (Wagenmaker, Nakamoto, … Levine; 2025) — https://arxiv.org/abs/2506.15799 — RL over the latent noise of a *frozen* BC diffusion policy. — "No-weight-update" baseline category in QAM; contrast to direct drift fine-tuning.
- **FlowRL: Taxonomy & Modular Framework for RL with Diffusion Policies** (Gao et al., 2026) — arXiv 2603.27450 `[id?]` — JAX taxonomy (action-gradient / Q-weighting / proximity / BPTT) + benchmark across Gym/DMC/IsaacLab. — Situates all three papers in one taxonomy; candidate common testbed.

## 4. RL backbones — on-policy, trust-region, MaxEnt, parallel-sim, distributional critics

- **REPPO: Relative Entropy Pathwise Policy Optimization** (Voelcker et al., 2025) — https://arxiv.org/abs/2507.11019 — On-policy pathwise gradients + on-policy value fn + MaxEnt + REPS-style KL; HL-Gauss critic. — **TruDi's direct code/algorithm backbone** (TruDi extends its KL to the denoising trajectory).
- **SAC: Soft Actor-Critic** (Haarnoja et al., ICML 2018) — https://arxiv.org/abs/1801.01290 — Canonical off-policy MaxEnt actor-critic, reparameterized actor. — The MaxEnt foundation AMDP scales to diffusion; SAC's reparam actor ≈ pathwise-gradient precursor.
- **MPO: Maximum a Posteriori Policy Optimisation** (Abdolmaleki et al., ICLR 2018) — https://arxiv.org/abs/1806.06920 — EM policy iteration with hard KL trust regions. — Template for the decoupled/per-step KL constraints in TruDi & AMDP.
- **TRPO** (Schulman et al., ICML 2015) — https://arxiv.org/abs/1502.05477 — Monotonic-improvement via a KL trust region. — Origin of the KL-trust-region principle TruDi adapts to diffusion.
- **PPO** (Schulman et al., 2017) — https://arxiv.org/abs/1707.06347 — Clipped-ratio surrogate trust region. — Universal on-policy baseline TruDi/GenPO/FPO build on or beat.
- **SPO: Simple Policy Optimization** (Xie et al., ICML 2025) — https://arxiv.org/abs/2401.16025 — Per-state KL/TV penalty instead of ratio clipping. — Modern trust-region PPO variant; TruDi baseline.
- **FastTD3** (Seo et al., 2025) — https://arxiv.org/abs/2505.22642 — Parallel-sim off-policy TD3 + distributional critic; humanoids in hours on one GPU. — Defines the parallel-sim/distributional-critic regime & IsaacLab/Playground benchmarks; key baseline.
- **Parallel Q-Learning (PQL)** (Li et al., ICML 2023) — https://arxiv.org/abs/2307.12983 — Decouples & parallelizes collection/policy/value learning for GPU sims. — Foundational "off-policy under massive parallelism" reference.
- **SHAC: Accelerated Policy Learning with Parallel Differentiable Simulation** (Xu et al., ICLR 2022) — arXiv 2204.07137 `[id?]` — Analytic gradients through short windows of a differentiable sim + critic. — Pathwise/analytic-gradient alternative; contextualizes REPPO/TruDi's pathwise choice.
- **HL-Gauss / "Stop Regressing"** (Farebrother et al., ICML 2024) — https://arxiv.org/abs/2403.03950 — Train value functions by classification over binned returns (cross-entropy). — The distributional critic REPPO/TruDi/FastTD3 use (151 bins).
- **Isaac Gym** (Makoviychuk et al., 2021) — arXiv 2108.10470 `[id?]` — End-to-end GPU physics + RL with thousands of envs. — The massively-parallel substrate (→ Isaac Lab) TruDi runs on.
- **FastDSAC / scalable MaxEnt RL for high-dim humanoids** (2026) — arXiv 2603.12612 `[id?]` — Dimension-wise entropy modulation + distributional critic to scale MaxEnt RL. — Contemporary of AMDP on *scalable online MaxEnt RL*.

## 5. Fast / few-step samplers & flow-matching foundations (the inference-cost axis → research problems)

- **Flow Matching for Generative Modeling** (Lipman et al., ICLR 2023) — https://arxiv.org/abs/2210.02747 — Simulation-free CNF training by regressing conditional vector fields. — Foundation of nearly all flow policies (FQL, FPO, ReinFlow).
- **Rectified Flow / Flow Straight and Fast** (Liu, Gong, Liu; ICLR 2023) — https://arxiv.org/abs/2209.03003 — Straight-path ODEs + "reflow" → one Euler step suffices. — Main route to one-step flow policies.
- **Consistency Models** (Song et al., ICML 2023) — https://arxiv.org/abs/2303.01469 — Map any PF-ODE point to its origin → 1–few step generation. — Few-step machinery behind Consistency-AC / Consistency Policy.
- **Consistency Trajectory Models (CTM)** (Kim et al., ICLR 2024) — https://arxiv.org/abs/2310.02279 — Arbitrary jumps on the PF-ODE; smooth NFE↔quality trade-off + score access. — Objective used by Consistency Policy; tunable NFE for policies.
- **Shortcut Models: One-Step Diffusion** (Frans, Hafner, Levine, Abbeel; 2024) — https://arxiv.org/abs/2410.12557 — Step-size-conditioned, self-consistent, one-stage variable/one-step sampler. — Single-stage few-step sampler well-suited to amortizing policy sampling.
- **MeanFlow: Mean Flows for One-step Generative Modeling** (Geng et al., NeurIPS 2025) — https://arxiv.org/abs/2505.13447 — Average-velocity identity → strong 1-NFE generation from scratch (no distillation). — From-scratch one-step recipe already being ported to Q-learning policies.
- **DDIM** (Song, Meng, Ermon; ICLR 2021) — https://arxiv.org/abs/2010.02502 — Deterministic non-Markovian reverse process; step-skipping. — Simplest training-free way to cut a diffusion policy's NFE (used as TruDi's eval ODE).
- **DPM-Solver** (Lu et al., NeurIPS 2022) — https://arxiv.org/abs/2206.00927 — High-order ODE solver, ~10–20 NFE, training-free. — Drop-in fast solver for a pretrained diffusion policy.
- **DMD: Distribution Matching Distillation** (Yin et al., CVPR 2024) — https://arxiv.org/abs/2311.18828 — Distill to 1-step by matching distributions (difference-of-scores KL gradient). — Distribution-level (vs trajectory-level) distillation of diffusion policies.
- **Consistency Policy** (Prasad et al., RSS 2024) — https://arxiv.org/abs/2405.07503 — Distill a teacher diffusion policy to 1–few steps (CTM) for visuomotor control. — Canonical few-step *policy*; prototype for the NFE-reduction research direction.
- **One-Step Diffusion Policy** (Wang et al., 2024) — https://arxiv.org/abs/2410.21257 — Distill a multi-step diffusion policy to a single-step action generator. — True 1-NFE policy inference target.
- **FlowPolicy** (Zhang et al., AAAI 2025) — https://arxiv.org/abs/2412.04987 — Consistency flow matching → one-step 3D manipulation. — Flow-matching + consistency one-step policy.
- **FLAME: one-NFE MaxEnt RL via Q-reweighted flow matching** (2026) — arXiv 2602.01606 `[id?]` — One-step MaxEnt RL by Q-reweighting a flow-matching objective. — Most direct fusion of fast flow + MaxEnt RL (cf. AMDP at 1 NFE).
- **One-Step Generative Policies with Q-Learning (MeanFlow reformulation)** (2025) — arXiv 2511.13035 `[id?]` — Ports MeanFlow to RL policies for one-step action generation. — Few-step actor trained under Q-learning.

## 6. Reward fine-tuning of generative models (RLHF-for-diffusion; context for the "tilt to e^{reward}" objective)

- **DDPO: Training Diffusion Models with RL** (Black et al., ICLR 2024) — https://arxiv.org/abs/2305.13301 — Denoising-as-MDP + PPO for non-differentiable rewards. — The policy-gradient alternative adjoint matching (QAM/AMDP) is positioned against.
- **DPOK** (Fan et al., NeurIPS 2023) — https://arxiv.org/abs/2305.16381 — KL-regularized reward maximization (≈ π_β·e^{τr}). — The objective QAM realizes *exactly* via adjoint matching rather than PG.
- **DRaFT** (Clark et al., ICLR 2024) — https://arxiv.org/abs/2309.17400 — Backprop a differentiable reward through (truncated) sampling. — The "differentiate-through-sampling" approach adjoint matching avoids (the instability QAM/TruDi cite).

## 7. Benchmarks / evaluation ecosystems

- **OGBench** (Park et al., ICLR 2025) — https://arxiv.org/abs/2410.20092 — Offline goal-conditioned RL suite (stitching, long-horizon). — QAM's (and FQL's) scoreboard.
- **D4RL** (Fu et al., 2020) — https://arxiv.org/abs/2004.07219 — Classic offline-RL datasets. — Where Diffusion-QL/IDQL/QSM were validated.
- **DeepMind Control Suite** (Tassa et al., 2018) — https://arxiv.org/abs/1801.00690 — MuJoCo continuous control. — AMDP's online benchmark.
- **Isaac Lab / Isaac Gym** — see §4 — TruDi's massively parallel substrate (MuJoCo Playground is the JAX counterpart).
