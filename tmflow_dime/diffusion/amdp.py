"""AMDP = DIME's off-policy framework with the actor objective swapped from reverse-KL
(pathwise, backprop-through-chain) to (reciprocal) Adjoint Matching (simulation-free drift
regression onto the critic Q-score). Everything else — replay buffer, distributional CrossQ
critic, soft Bellman, auto-alpha temperature, dm_control env, eval — is inherited from DIME
UNCHANGED. This is the paper's own objective ablation, realized as a thin subclass.

Differences from DIME (Table 3 / Sec. 3):
  * Policy SDE: Dirac prior X_0=0 + geometric sigma + controlled drift (vs DIME's Gaussian-
    prior DIS).  -> the sampler is diffusion/od/amdp_sampling.py:amdp_sample
  * Squash: erf (vs tanh).
  * Actor loss: 1/2||u_theta - sigma(1/alpha) grad_X1 Q||^2 at reciprocal-bridge points,
    NO backprop through the rollout (vs DIME's -Q + alpha*pathwise_logpi).
  * Entropy: kinetic-energy lower bound L_ENT (returned as running_costs=-L_ENT so DIME's
    soft Bellman and alpha-dual are reused verbatim; we set target_entropy = -amdp_target).

v1 (this file): pure adjoint matching + alpha-dual, NO L2-drift trust region. Validated to
learn first; the trust region (Eq.18, dual lambda) is the planned v2 increment.
"""
import jax
import jax.numpy as jnp
from functools import partial

from diffusion.dime import DIME
from diffusion.od.amdp_sampling import amdp_sample, amdp_rollout, amdp_objective, _AMDP


class AMDP(DIME):
    def _setup_model(self, reset=False) -> None:
        super()._setup_model(reset=reset)
        A = int(self.action_space.shape[0])
        N = int(self.cfg.alg.actor.diff_steps)
        smin = float(self.cfg.alg.actor.sigma_min)
        smax = float(self.cfg.alg.actor.sigma_max)
        # publish AMDP constants for update_actor (fixed-signature, reads module-level holder)
        _AMDP.update(action_dim=A, num_steps=N, sigma_min=smin, sigma_max=smax)
        # swap the sampler used by eval + the critic's next-action/soft-Bellman term.
        # one partial serves both live and target: the model_state is passed at call time.
        samp = partial(amdp_sample, action_dim=A, num_steps=N, sigma_min=smin, sigma_max=smax)
        self.policy.sampler = samp
        self.policy.target_sampler = samp
        # sign convention: running_costs = -L_ENT, and DIME's update_temperature drives
        # run_costs -> target_entropy. We want L_ENT -> amdp_target, so target_entropy = -amdp_target.
        amdp_target = float(self.cfg.alg.actor.ent_target_mult) * A  # e.g. -dim(A)
        self.target_entropy = -amdp_target

    @staticmethod
    @partial(jax.jit, static_argnames=["q_reduce_fn", "sampler"])
    def update_actor(
        actor_state,
        qf_state,
        ent_coef_state,
        observations,
        n_env_interacts,
        key,
        z_atoms,
        sampler,
        q_reduce_fn,
    ):
        A = _AMDP["action_dim"]
        N = _AMDP["num_steps"]
        smin = _AMDP["sigma_min"]
        smax = _AMDP["sigma_max"]
        key, roll_key, obj_key, dropout_key = jax.random.split(key, 4)
        alpha = ent_coef_state.apply_fn({"params": ent_coef_state.params}, n_env_interacts)

        score_apply = actor_state.apply_fn[0]
        # 1) controlled rollout (stop-grad) -> terminal latent X_1, action, entropy LB.
        fwd_sg = jax.lax.stop_gradient(actor_state.params["params"]["fwd_params"])
        action, x1, ent_lb, _ = amdp_rollout(
            score_apply, fwd_sg, observations, roll_key,
            action_dim=A, num_steps=N, sigma_min=smin, sigma_max=smax, deterministic=False,
        )
        action = jax.lax.stop_gradient(action)
        x1 = jax.lax.stop_gradient(x1)

        # 2) Q-score grad_a Q at the rolled-out action (frozen critic).
        def q_sum(a):
            qf = qf_state.apply_fn(
                {"params": qf_state.params, "batch_stats": qf_state.batch_stats},
                observations, a, rngs={"dropout": dropout_key}, train=False,
            )
            q1 = jnp.sum(qf[0] * z_atoms, axis=-1)
            q2 = jnp.sum(qf[1] * z_atoms, axis=-1)
            return q_reduce_fn(jnp.stack([q1, q2], axis=0), axis=0).sum()

        grad_a_Q = jax.grad(q_sum)(action)

        # 3) adjoint-matching regression — only u_theta(fwd_params) is differentiated.
        def actor_loss(params):
            fwd = params["params"]["fwd_params"]
            mse, _ = amdp_objective(
                score_apply, fwd, fwd, observations, x1, grad_a_Q,
                jax.lax.stop_gradient(alpha), obj_key,
                num_steps=N, sigma_min=smin, sigma_max=smax,
            )
            return mse.mean(), ent_lb.mean()

        (loss, ent_lb_m), grads = jax.value_and_grad(actor_loss, has_aux=True)(actor_state.params)
        actor_state = actor_state.apply_gradients(grads=grads)
        metrics = {
            "entropy": 0.0,
            "run_costs": -ent_lb_m,   # = -L_ENT; consumed by DIME soft Bellman + alpha-dual
            "sto_costs": 0.0,
            "terminal_costs": 0.0,
            "amdp_mse": loss,
            "alpha": alpha,
            "ent_lb": ent_lb_m,
            "qscore_norm": jnp.linalg.norm(grad_a_Q, axis=-1).mean(),
        }
        return actor_state, qf_state, loss, key, [metrics, {}]
