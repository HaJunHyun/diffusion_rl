"""TMFlow = DIME's off-policy framework with the actor swapped to a beta-conditioned FLOW
learned by STANDARD tilt matching (ITM, VP interpolant), and the critic = soft Bellman whose
entropy is the DIVERGENCE-FREE companion-SDE surrogate
    H_lb^flow(s) = d*log2 - E_flow[ int_0^1 (2/sigma_t^2) ||b_theta(t,Y_t,s)||^2 dt ],
estimated along the flow's own ODE (sigma_t^2 = pi*cot(pi t/2) for the VP interpolant; b_0=0).
=> NO derivative estimators anywhere: no grad_a Q (tilt matching replaces it), no CNF divergence
/ Hutchinson (the surrogate replaces it), no TI beta-grid. Matches the two pasted documents
(flow-tilt representation + divergence-free entropy surrogate). alpha is auto-tuned against the
surrogate entropy. Reuses DIME's distributional critic + replay + env + eval UNCHANGED.
See paper_notes/proposal.md and RESEARCH_NOTES.md.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
from functools import partial
from gymnasium import spaces

from diffusion.dime import DIME
from diffusion.od.flow_sampling import (
    _TMFLOW, setup_constants, flow_sample, flow_actor_init, ode_latents, apply_v,
    flow_action_entropy, companion_sde_weight, two_hot, critic_q_min, INTERP,
)
from diffusion.flow_policy import erf_squash


class TMFlow(DIME):
    def _obs_dim(self):
        if isinstance(self.observation_space, spaces.Dict):
            return int(spaces.flatten(self.observation_space, self.observation_space.sample()).shape[0])
        return int(self.observation_space.shape[0])

    def _setup_model(self, reset=False) -> None:
        super()._setup_model(reset=reset)
        A = int(self.action_space.shape[0])
        N = int(self.cfg.alg.actor.diff_steps)
        smin = float(self.cfg.alg.actor.sigma_min); smax = float(self.cfg.alg.actor.sigma_max)
        ac = self.cfg.alg.actor; cc = self.cfg.alg.critic
        setup_constants(
            A, N, smin, smax,
            alpha=float(ac.get("alpha", 1.0)),
            n_beta_act=int(ac.get("n_beta_act", 11)),
            k_act=int(ac.get("k_act", 8)),
            interpolant=str(ac.get("interpolant", "vp")),
            center_reward=bool(ac.get("center_reward", True)),
            itm_exact=bool(ac.get("itm_exact", True)),
            tilt_clip=float(ac.get("tilt_clip", 5.0)),
            use_velocity_tr=bool(ac.get("use_velocity_tr", False)),
            vtr_lambda=float(ac.get("vtr_lambda", 1.0)),
            b0_coef=float(ac.get("b0_coef", 1.0)),
            ent_eps=float(ac.get("ent_eps", 0.05)),
            pure_doc=bool(ac.get("pure_doc", False)),
            pure_h=float(ac.get("pure_h", 0.2)),
            det_z0=bool(ac.get("det_z0", False)),
        )
        # --- fail-loud config validation (no silent fallbacks) ---
        assert _TMFLOW["interpolant"] in INTERP, \
            f"[TMFlow] interpolant must be one of {list(INTERP)}, got {_TMFLOW['interpolant']!r}"
        assert _TMFLOW["n_beta_act"] >= 2, "[TMFlow] n_beta_act must be >= 2"
        assert 0.0 < _TMFLOW["ent_eps"] < 0.5, \
            f"[TMFlow] ent_eps must be in (0,0.5), got {_TMFLOW['ent_eps']}"
        _mode = "PURE-DOC(mirror-descent diagnostic)" if _TMFLOW["pure_doc"] else "beta-cond-sweep(anneal 0->1)"
        print(f"[TMFlow cfg] mode={_mode} interp={_TMFLOW['interpolant']} itm=standard "
              f"center={_TMFLOW['center_reward']} exact_itm={_TMFLOW['itm_exact']} "
              f"n_beta_act={_TMFLOW['n_beta_act']} k_act={_TMFLOW['k_act']} "
              f"pure_h={_TMFLOW['pure_h']} ent_eps={_TMFLOW['ent_eps']} "
              f"entropy=divfree-surrogate alpha0={self.ent_coef_params['init']} "
              f"ent_type={self.ent_coef_params['type']}", flush=True)
        # build the FLOW actor and REPLACE DIME's score-net actor (the score-net has no beta input)
        self.key, ik = jax.random.split(self.key, 2)
        obs_dim = self._obs_dim()
        net, actor_state = flow_actor_init(ik, self.cfg, A, obs_dim)
        _, target_actor_state = flow_actor_init(ik, self.cfg, A, obs_dim)
        self.policy.actor_model = net
        self.policy.actor_state = actor_state
        self.policy.target_actor_state = target_actor_state
        self.policy.sampler = flow_sample
        self.policy.target_sampler = flow_sample
        # TI is a target-net soft backup (not the CrossQ concat trick)
        self.crossq_style = False
        # auto-alpha: actor returns run_costs = -H (value-only entropy); DIME's update_temperature
        # drives run_costs -> target_entropy, i.e. H -> -target_entropy. target_ent_mult*A by default.
        self.target_entropy = float(ac.get("target_ent_mult", 1.0)) * A

    def warmstart_from_pairs(self, pairs_npz, n_steps=3000, batch=1024, lr=1.0e-3):
        """Warm-start the flow actor by CFM-distilling it to AMDP (state, action) pairs (beta=1)
        + the beta=0 uniform boundary. Gives a good init so the value-only tilt has adv>0."""
        import optax
        from diffusion.flow_policy import inv_erf_squash, cfm_distill_loss, beta0_boundary_loss
        d = np.load(pairs_npz)
        S = jnp.asarray(d["states"]); acts = jnp.asarray(d["actions"])
        k = _TMFLOW["k"]; base_std = _TMFLOW["base_std"]; A = _TMFLOW["action_dim"]
        net = self.policy.actor_model
        x1 = inv_erf_squash(acts, k)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
        params = self.policy.actor_state.params
        opt_state = opt.init(params)

        @jax.jit
        def step(params, opt_state, sb, x1b, key):
            def loss(p):
                k1, k2 = jax.random.split(key)
                interp = _TMFLOW["interpolant"]
                lc = cfm_distill_loss(net, {"params": p}, k1, x1b, sb, base_std, interpolant=interp)
                lb = beta0_boundary_loss(net, {"params": p}, k2, sb, A, base_std, interpolant=interp)
                return lc + lb
            l, g = jax.value_and_grad(loss)(params)
            u, opt_state = opt.update(g, opt_state)
            return optax.apply_updates(params, u), opt_state, l

        rng = np.random.default_rng(0); n = S.shape[0]; key = self.key
        for it in range(n_steps):
            idx = rng.integers(0, n, batch)
            key, sk = jax.random.split(key)
            params, opt_state, l = step(params, opt_state, S[idx], x1[idx], sk)
            if it % 500 == 0:
                print(f"  warmstart step {it} distill_loss {float(l):.4f}", flush=True)
        self.policy.actor_state = self.policy.actor_state.replace(params=params)
        self.policy.target_actor_state = self.policy.target_actor_state.replace(params=params)
        self.key = key
        print(f"warm-start done: flow distilled to AMDP actor over {n_steps} steps.", flush=True)

    # --------------- critic: soft Bellman + divergence-free entropy surrogate ------
    @staticmethod
    @partial(jax.jit, static_argnames=["crossq_style", "use_bnstats_from_live_net", "sampler",
                                       "num_atoms", "v_min", "v_max", "entr_coeff"])
    def update_critic(crossq_style, use_bnstats_from_live_net, gamma, actor_state, qf_state,
                      ent_coef_state, observations, actions, next_observations, rewards, dones,
                      n_env_interacts, num_atoms, z_atoms, v_min, v_max, entr_coeff, key, sampler):
        # DIME passes the TARGET actor as `actor_state`. Soft Bellman with the divergence-free entropy
        # surrogate H_lb^flow (companion-SDE path-ELBO) -- NO TI beta-grid, NO CNF divergence.
        A = _TMFLOW["action_dim"]; N = _TMFLOW["num_steps"]
        base_std = _TMFLOW["base_std"]; k = _TMFLOW["k"]; ent_eps = _TMFLOW["ent_eps"]
        alpha = ent_coef_state.apply_fn({"params": ent_coef_state.params}, n_env_interacts)
        key, dkey, ekey = jax.random.split(key, 3)
        # next action a'~pi(.|s') AND its entropy surrogate, both along ONE flow ODE (target actor)
        a_next, H_next = flow_action_entropy(actor_state, actor_state.params, next_observations, ekey,
                                             1.0, A, N, base_std, k, ent_eps)
        Q_next = critic_q_min(qf_state, qf_state.target_params, qf_state.target_batch_stats,
                              next_observations, a_next, z_atoms, dkey)
        # Drop the state/action-INDEPENDENT d*log2 from the BACKUP for numerical conditioning: it shifts
        # every Q by ~alpha*d*log2/(1-gamma) and can saturate the categorical atoms (the old TI failure
        # mode). H_backup = H_next - d*log2 = -energy. The constant is a GLOBAL Q-shift, so it cancels in
        # the actor tilt after per-state centering. Raw entropy is still logged + used by the alpha dual.
        H_const = A * jnp.log(2.0)
        H_backup = H_next - H_const
        V_next = jax.lax.stop_gradient(Q_next + alpha * H_backup)      # Q(s',a') + alpha*(-energy)
        target_dist = jax.lax.stop_gradient(two_hot(rewards + (1.0 - dones) * gamma * V_next,
                                                    v_min, v_max, num_atoms))

        def ce_loss(params, batch_stats, dk):
            qd, state_updates = qf_state.apply_fn(
                {"params": params, "batch_stats": batch_stats},
                observations, actions, rngs={"dropout": dk}, mutable=["batch_stats"], train=True)
            q1, q2 = qd[0], qd[1]
            def ce(pred):
                return -jnp.mean(jnp.sum(target_dist * jnp.log(pred + 1e-15), axis=-1))
            loss = ce(q1) + ce(q2)
            qmean = jnp.mean(jnp.sum(q1 * z_atoms, axis=-1))
            return loss, (state_updates, qmean)

        (loss, (state_updates, qmean)), grads = jax.value_and_grad(ce_loss, has_aux=True)(
            qf_state.params, qf_state.batch_stats, dkey)
        qf_state = qf_state.apply_gradients(grads=grads)
        qf_state = qf_state.replace(batch_stats=state_updates["batch_stats"])
        metrics = {"critic_loss": loss, "current_q_values": qmean, "next_q_values": jnp.mean(V_next),
                   "entropy_next_raw": jnp.mean(H_next), "entropy_next_backup": jnp.mean(H_backup)}
        return qf_state, metrics, key

    # ----------------------------- actor: value-only tilt matching ----------------
    @staticmethod
    @partial(jax.jit, static_argnames=["q_reduce_fn", "sampler"])
    def update_actor(actor_state, qf_state, ent_coef_state, observations, n_env_interacts,
                     key, z_atoms, sampler, q_reduce_fn):
        A = _TMFLOW["action_dim"]; N = _TMFLOW["num_steps"]
        base_std = _TMFLOW["base_std"]; k = _TMFLOW["k"]; ent_eps = _TMFLOW["ent_eps"]
        alpha = ent_coef_state.apply_fn({"params": ent_coef_state.params}, n_env_interacts)  # auto-tuned

        if _TMFLOW["pure_doc"]:
            # ===== PURE-DOC iterative tilting / MIRROR-DESCENT DIAGNOSTIC: single NON-conditioned net
            # (beta=1 fixed => net ignores beta), ONE ITM tilt step per update. NOTE: repeated with a
            # frozen critic this accumulates ~ rho_ref*exp(n*h*R) over n updates -- it is NOT the exact
            # AMDP one-shot target rho_ref*exp(R). It is a DIAGNOSTIC; for exact reference->Boltzmann
            # annealing use the beta-conditioned sweep (beta grid 0->1) below. =====
            K = _TMFLOW["k_act"]; h = _TMFLOW["pure_h"]; clip = _TMFLOW["tilt_clip"]
            center = _TMFLOW["center_reward"]
            B0 = observations.shape[0]; obs_r = jnp.repeat(observations, K, axis=0); Bm = B0 * K
            src = jax.lax.stop_gradient(actor_state.params)
            key, k1, k2, k3, k4, ke = jax.random.split(key, 6)
            one = jnp.ones((Bm, 1))                                   # beta=1 always (non-conditioned)
            y, _ = ode_latents(actor_state, src, obs_r, k1, 1.0, N, base_std, A)  # sample deployed flow
            q = critic_q_min(qf_state, qf_state.params, qf_state.batch_stats,
                             obs_r, erf_squash(y, k), z_atoms, k4)
            R = q / alpha; Rk = R.reshape(B0, K)
            base = jnp.mean(Rk, axis=1, keepdims=True) if center else 0.0
            Rbar = (Rk - base).reshape(Bm)
            coef = jnp.exp(jnp.clip(h * Rbar, -clip, clip))[:, None]  # e^{h Rbar}, one step
            z = base_std * jax.random.normal(k2, y.shape)
            t = jax.random.uniform(k3, (Bm, 1), minval=1e-4, maxval=1 - 1e-4)
            at, bt, adt, bdt = INTERP["vp"](t)                       # VP interpolant
            I_t = at * z + bt * y; Idot = adt * z + bdt * y
            v_src = apply_v(actor_state, src, I_t, obs_r, t, one)     # current flow velocity (sg)

            def aloss_pure(p):
                v_hat = apply_v(actor_state, p, I_t, obs_r, t, one)
                T = v_src + (coef - 1.0) * (Idot - jax.lax.stop_gradient(v_hat))   # doc ITM target
                return 0.5 * jnp.mean(jnp.sum((v_hat - T) ** 2, axis=-1))

            g = jax.grad(aloss_pure)(actor_state.params)
            updates, opt_state = actor_state.tx.update(g, actor_state.opt_state, actor_state.params)
            actor_state = actor_state.replace(params=optax.apply_updates(actor_state.params, updates),
                                              opt_state=opt_state, step=actor_state.step + 1)
            _, Hs = flow_action_entropy(actor_state, jax.lax.stop_gradient(actor_state.params),
                                        obs_r, ke, 1.0, A, N, base_std, k, ent_eps)
            H = jnp.mean(Hs)
            metrics = {"entropy": H, "entropy_raw": H, "entropy_backup": H - A * jnp.log(2.0),
                       "run_costs": -H, "sto_costs": 0.0, "terminal_costs": 0.0,
                       "adv_mag": jnp.mean(jnp.abs(Rbar)), "alpha": alpha, "tilt_kl": 0.5 * h * h * jnp.var(R)}
            return actor_state, qf_state, jnp.array(0.0), key, [metrics, {}]

        # ===== else: beta-conditioned sweep (reference->Boltzmann annealing over a beta grid 0->1) =====
        nba = _TMFLOW["n_beta_act"]; K = _TMFLOW["k_act"]
        center = _TMFLOW["center_reward"]; exact = _TMFLOW["itm_exact"]
        clip = _TMFLOW["tilt_clip"]; use_vtr = _TMFLOW["use_velocity_tr"]
        vtr_lam = _TMFLOW["vtr_lambda"]; b0c = _TMFLOW["b0_coef"]
        interp = INTERP[_TMFLOW["interpolant"]]
        B0 = observations.shape[0]
        obs_r = jnp.repeat(observations, K, axis=0)
        Bm = B0 * K
        bg = jnp.linspace(0.0, 1.0, nba)
        delta = 1.0 / (nba - 1)                   # tilt step h per stage
        old_params = actor_state.params           # frozen anchor for the OPTIONAL velocity TR

        def body(carry, beta_m):                  # scan over the beta-grid: standard ITM, compile ONCE
            params, opt_state, key = carry
            src = jax.lax.stop_gradient(params)   # iterative refinement: source = current (sg) flow
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            # endpoint y ~ nu_{beta_m}. beta=0 is the EXACT VP reference (rho_ref) -- sample it directly
            # as N(0, base_std^2), do NOT approximate it through the net's ODE.
            def _y_beta0(_):
                return base_std * jax.random.normal(k1, (Bm, A))
            def _y_flow(_):
                return ode_latents(actor_state, src, obs_r, k1, beta_m, N, base_std, A)[0]
            y = jax.lax.cond(beta_m <= 1e-8, _y_beta0, _y_flow, operand=None)
            q = critic_q_min(qf_state, qf_state.params, qf_state.batch_stats,
                             obs_r, erf_squash(y, k), z_atoms, k4)
            R = q / alpha                                          # tilt reward R = Q/alpha at the endpoint
            Rk = R.reshape(B0, K)
            base = jnp.mean(Rk, axis=1, keepdims=True) if center else 0.0   # per-state baseline (centering CV)
            Rbar = (Rk - base).reshape(Bm)
            ex = jnp.clip(delta * Rbar, -clip, clip)              # h*Rbar, clamped => no exp overflow
            coef = (jnp.exp(ex) if exact else (1.0 + ex))[:, None]              # e^{h Rbar} (or first-order)
            # variance-preserving stochastic interpolant I_t = a_t z + b_t y  (z ~ rho_ref)
            z = base_std * jax.random.normal(k2, y.shape)
            t = jax.random.uniform(k3, (Bm, 1), minval=1e-4, maxval=1 - 1e-4)
            at, bt, adt, bdt = interp(t)
            I_t = at * z + bt * y
            Idot = adt * z + bdt * y
            beta_next = beta_m + delta
            # source velocity b_{t,beta_m}; beta=0 is EXACTLY v_{t,0}=0 for the VP reference (not the net)
            def _vsrc_beta0(_):
                return jnp.zeros_like(Idot)
            def _vsrc_flow(_):
                return apply_v(actor_state, src, I_t, obs_r, t, jnp.full((Bm, 1), beta_m))
            v_src = jax.lax.cond(beta_m <= 1e-8, _vsrc_beta0, _vsrc_flow, operand=None)

            def aloss(p):
                v_hat = apply_v(actor_state, p, I_t, obs_r, t, jnp.full((Bm, 1), beta_next))
                # standard ITM (document): T = v_src + (e^{h Rbar}-1)(Idot - sg[v_hat]); loss ||v_hat - T||^2
                T = v_src + (coef - 1.0) * (Idot - jax.lax.stop_gradient(v_hat))
                itm = 0.5 * jnp.mean(jnp.sum((v_hat - T) ** 2, axis=-1))
                b0 = jnp.mean(apply_v(actor_state, p, I_t, obs_r, t, jnp.zeros((Bm, 1))) ** 2)  # VP: v(beta=0)=0
                loss = itm + b0c * b0
                if use_vtr:
                    # AMDP/SOC-aligned control-space TR: 1/2||u_theta-u_old||^2 = (2/sigma_t^2)||b-b_old||^2,
                    # with the SAME VP companion-SDE weight the entropy surrogate uses.
                    v_old = apply_v(actor_state, jax.lax.stop_gradient(old_params), I_t, obs_r, t,
                                    jnp.full((Bm, 1), beta_next))
                    w_tr = companion_sde_weight(t, ent_eps)[:, 0]
                    tr = jnp.mean(w_tr * jnp.sum((v_hat - v_old) ** 2, axis=-1))
                    loss = loss + vtr_lam * tr
                return loss

            g = jax.grad(aloss)(params)
            updates, opt_state = actor_state.tx.update(g, opt_state, params)
            params = optax.apply_updates(params, updates)
            kl_stage = 0.5 * (delta ** 2) * jnp.var(R)            # tilt-step KL ~ (h^2/2)Var[R] (document)
            # TR diagnostics (logged regardless of use_vtr): weighted + unweighted control-space drift
            w_tr = companion_sde_weight(t, ent_eps)[:, 0]
            v_now = apply_v(actor_state, jax.lax.stop_gradient(params), I_t, obs_r, t, jnp.full((Bm, 1), beta_next))
            v_old_d = apply_v(actor_state, jax.lax.stop_gradient(old_params), I_t, obs_r, t, jnp.full((Bm, 1), beta_next))
            dv2 = jnp.sum((v_now - v_old_d) ** 2, axis=-1)
            return (params, opt_state, key), (jnp.mean(jnp.abs(Rbar)), kl_stage,
                                              jnp.mean(w_tr * dv2), jnp.mean(dv2), jnp.mean(w_tr))

        (params, opt_state, key), (advs, kls, vtrs, vtr_unws, ews) = jax.lax.scan(
            body, (actor_state.params, actor_state.opt_state, key), bg[:-1])
        actor_state = actor_state.replace(params=params, opt_state=opt_state,
                                          step=actor_state.step + (nba - 1))

        # alpha dual: divergence-free entropy surrogate H_lb^flow at the deployed (beta=1) policy
        key, ke = jax.random.split(key)
        _, H = flow_action_entropy(actor_state, jax.lax.stop_gradient(actor_state.params),
                                   obs_r, ke, 1.0, A, N, base_std, k, ent_eps)
        H = jnp.mean(H)
        metrics = {"entropy": H, "entropy_raw": H, "entropy_backup": H - A * jnp.log(2.0),
                   "run_costs": -H, "sto_costs": 0.0, "terminal_costs": 0.0,
                   "adv_mag": jnp.mean(advs), "alpha": alpha, "tilt_kl": jnp.sum(kls),
                   "vtr": jnp.mean(vtrs), "vtr_unweighted": jnp.mean(vtr_unws),
                   "energy_weight_mean": jnp.mean(ews)}
        return actor_state, qf_state, jnp.array(0.0), key, [metrics, {}]
