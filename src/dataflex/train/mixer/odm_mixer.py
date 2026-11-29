from dataflex.core.registry import register_mixer
from dataflex.utils.logging import logger
from .base_mixer import Mixer

import numpy as np
import torch
import torch.distributed as dist
import os

@register_mixer("odm")
class ODMMixer(Mixer):
    def __init__(self, mixture_manager, alpha=0.90, warmup_steps=None, output_dir=None, 
                 accelerator=None, initial_proportions=None,
                 reward_update_mode: str = "per_step_domain", **kwargs):
        """
        Initialize Online Data Mixing (ODM) Mixer based on Multi-Armed Bandits (Exp3).
        
        ODM uses Exp3 with Moving Average to dynamically adjust domain weights during training.
        Key formula: R_hat_t = alpha * R_hat_{t-1} + (1-alpha) * (reward_t / pi_{t-1})
        
        Args:
            mixture_manager: The mixture manager object
            alpha: Smoothing factor for moving average
            warmup_steps: Number of warmup steps before dynamic updates; None/0 inherits outer warmup_step
            output_dir: Output directory for saving weight logs
            accelerator: Accelerator object for distributed training
            initial_proportions: Initial domain proportions. If None, uses uniform distribution.
            reward_update_mode: 'per_step_domain' (default: zero-overhead per-sample domain-grouped
                EMA at every optimizer step) or 'legacy_last_batch' (single scalar batch at mix()).
            reward_scale: Scale factor for loss values to amplify signal
            min_exploration_rate: Minimum exploration rate to maintain algorithm sensitivity
        """
        super().__init__(mixture_manager)
        if reward_update_mode not in ("per_step_domain", "legacy_last_batch"):
            raise ValueError(
                f"reward_update_mode must be 'per_step_domain' or 'legacy_last_batch', got '{reward_update_mode}'"
            )
        self.alpha = float(alpha)
        self.warmup_steps = int(0 if warmup_steps is None else warmup_steps)
        self.output_dir = output_dir
        self.accelerator = accelerator
        self.reward_update_mode = reward_update_mode
        
        # Reward scaling to amplify loss signal for better differentiation
        self.reward_scale = float(kwargs.get('reward_scale', 15.0))
        
        # Minimum exploration rate to prevent algorithm from "freezing" in late stages
        self.min_exploration_rate = float(kwargs.get('min_exploration_rate', 0.03))
        
        # Number of domains
        self.k = len(self.mixture_manager.names)
        
        # Initialize proportions
        if initial_proportions is not None:
            initial_proportions = np.array(initial_proportions, dtype=float)
            if len(initial_proportions) == self.k:
                self.initial_proportions = initial_proportions / np.sum(initial_proportions)
                logger.info(f"[ODMMixer] Using provided initial proportions: {self.initial_proportions}")
            else:
                logger.warning(f"[ODMMixer] Initial proportions mismatch. Using uniform distribution.")
                self.initial_proportions = np.ones(self.k) / self.k
        elif hasattr(self.mixture_manager, 'initial_proportions') and self.mixture_manager.initial_proportions is not None:
            init_props = np.array(self.mixture_manager.initial_proportions, dtype=float)
            if len(init_props) == self.k:
                self.initial_proportions = init_props / np.sum(init_props)
                logger.info(f"[ODMMixer] Using initial proportions from mixture_manager: {self.initial_proportions}")
            else:
                self.initial_proportions = np.ones(self.k) / self.k
        else:
            self.initial_proportions = np.ones(self.k) / self.k
            logger.info(f"[ODMMixer] Using uniform initial distribution")
        
        # Current domain sampling policy π_t
        self.domain_weights = self.initial_proportions.copy()
        
        # Estimated rewards (moving average, NOT cumulative sum)
        self.estimated_rewards = np.zeros(self.k)
        self._domain_seen = np.zeros(self.k, dtype=np.int64)
        self._step_counter = 0
        self._pending_loss_sum = np.zeros(self.k, dtype=np.float64)
        self._pending_count = np.zeros(self.k, dtype=np.float64)
        
        # Exploration rate ε_t
        self.exploration_rate = 1.0 / self.k
        
        # Track previous batch info for legacy_last_batch reward computation
        self.prev_batch_info = None
        
        logger.info(
            f"[ODMMixer] Initialized: K={self.k}, alpha={self.alpha}, warmup={self.warmup_steps}, "
            f"mode={self.reward_update_mode}"
        )
        logger.info(f"[ODMMixer] Scaling: reward_scale={self.reward_scale}, min_eps={self.min_exploration_rate}")
        logger.info(f"[ODMMixer] Domain names: {self.mixture_manager.names}")
    
    def _compute_exploration_rate(self, t):
        """
        Compute exploration rate: ε_t = max{min_eps, min{1/K, sqrt(ln(K) / (K * t))}}
        The min_eps floor ensures algorithm maintains sensitivity in late stages.
        """
        if t <= 0:
            return 1.0 / self.k
        decay_term = np.sqrt(np.log(self.k) / (self.k * t))
        calculated_rate = min(1.0 / self.k, decay_term)
        # Apply floor to maintain minimum exploration (annealing with lower bound)
        return max(self.min_exploration_rate, calculated_rate)
    
    def _update_policy(self, step_t):
        """
        Update sampling policy using Exp3 algorithm.
        π_t(D_i) ∝ exp(ε_{t-1} * R̂_i) * (1 - K*ε_t) + ε_t
        """
        # Validate estimated_rewards
        if not np.all(np.isfinite(self.estimated_rewards)):
            logger.warning(f"[ODMMixer] Invalid estimated_rewards, resetting to 0")
            self.estimated_rewards[:] = 0.0
        
        # Store previous exploration rate
        prev_eps = self.exploration_rate
        
        # Compute new exploration rate
        self.exploration_rate = self._compute_exploration_rate(step_t)
        
        # Compute exp(prev_eps * R̂_i) for each domain
        x = prev_eps * self.estimated_rewards
        x = x - np.max(x)
        x = np.clip(x, -5.0, 0.0)  # Prevent overflow
        exp_scaled_rewards = np.exp(x)
        total_exp = np.sum(exp_scaled_rewards)

        # Safety check
        if not np.isfinite(total_exp) or total_exp <= 0:
            logger.warning(f"[ODMMixer] Invalid exp sum, resetting to initial proportions")
            self.domain_weights = self.initial_proportions.copy()
            self.estimated_rewards[:] = 0.0
            return

        # scaling_factor = (1 - K*ε_t) / Σ exp(...)
        numerator = max(0.0, 1.0 - self.k * self.exploration_rate)
        scaling_factor = numerator / total_exp
        
        # w_i = exp(...) * scaling_factor + ε_t
        self.domain_weights = exp_scaled_rewards * scaling_factor + self.exploration_rate

        # Normalize
        if np.all(np.isfinite(self.domain_weights)) and np.sum(self.domain_weights) > 0:
            self.domain_weights = self.domain_weights / np.sum(self.domain_weights)
            self.domain_weights = np.maximum(self.domain_weights, 1e-8)
            self.domain_weights = self.domain_weights / np.sum(self.domain_weights)
        else:
            logger.warning(f"[ODMMixer] Invalid weights after update, resetting")
            self.domain_weights = self.initial_proportions.copy()
            self.estimated_rewards[:] = 0.0
    
    def _update_reward_from_batch(self, batch_loss, domain_id):
        """
        Update estimated reward using moving average (ODM core formula).
        R̂_t = alpha * R̂_{t-1} + (1-alpha) * (reward / π_{t-1})
        
        This is the KEY difference from standard Exp3: using moving average instead of cumulative sum.
        """
        if not np.isfinite(batch_loss):
            logger.warning(f"[ODMMixer] Invalid batch_loss: {batch_loss}, skipping update")
            return
        
        # Scale loss to amplify signal for Exp3 algorithm
        # Current loss range: ~3-12, scaled to ~150-600 for better differentiation
        reward = batch_loss * self.reward_scale
        
        # Get previous policy probability for importance weighting
        prob = max(self.domain_weights[domain_id], 1e-8)
        
        # Importance-weighted reward
        importance_weighted_reward = reward / prob
        
        if not np.isfinite(importance_weighted_reward):
            logger.warning(f"[ODMMixer] Invalid importance_weighted_reward, skipping")
            return
        
        # CRITICAL: Moving average update (not cumulative sum!)
        # In `per_step_domain` mode, all observed domains update each step using
        # the Rao-Blackwellized expected step size `prob * (1 - alpha)` of ODM's
        # single-arm bandit rule (preserving the exact fixed point `reward / prob`
        # without `1 / small_prob` overshoot), with unbiased first-step init.
        if self.reward_update_mode == "per_step_domain":
            if self._domain_seen[domain_id] == 0:
                new_estimate = importance_weighted_reward
            else:
                step_lr = prob * (1.0 - self.alpha)
                old_estimate = self.estimated_rewards[domain_id]
                new_estimate = (1.0 - step_lr) * old_estimate + step_lr * importance_weighted_reward
        else:
            old_estimate = self.estimated_rewards[domain_id]
            new_estimate = self.alpha * old_estimate + (1.0 - self.alpha) * importance_weighted_reward
        
        # Validate and clip for numerical stability
        if np.isfinite(new_estimate):
            self.estimated_rewards[domain_id] = np.clip(new_estimate, -10000.0, 10000.0)
            self._domain_seen[domain_id] += 1
        else:
            logger.warning(f"[ODMMixer] Invalid new_estimate for domain {domain_id}, keeping old value")

    def _flush_pending_domain_rewards(self) -> None:
        """Synchronize accumulated micro-batch per-domain losses across ranks and co-evolve policy."""
        loss_sum = self._pending_loss_sum.copy()
        counts = self._pending_count.copy()
        self._pending_loss_sum.fill(0.0)
        self._pending_count.fill(0.0)

        if dist.is_available() and dist.is_initialized():
            device = (
                self.accelerator.device
                if (self.accelerator is not None and getattr(self.accelerator, "device", None) is not None)
                else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            )
            stats = torch.tensor(np.stack([loss_sum, counts], axis=0), dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            loss_sum, counts = stats[0].cpu().numpy(), stats[1].cpu().numpy()

        if not np.any(counts > 0):
            return

        self._step_counter += 1
        for domain_id in range(self.k):
            if counts[domain_id] > 0:
                mean_loss = float(loss_sum[domain_id] / counts[domain_id])
                self._update_reward_from_batch(mean_loss, domain_id)

        # Co-evolve internal sampling policy in memory once warmup completes
        # (`_step_counter >= warmup_steps`, so after 22 warmup steps `step=22`
        # already holds an actively updated policy) without rebuilding DataLoader.
        if self.reward_update_mode == "per_step_domain" and self._step_counter >= max(1, self.warmup_steps):
            self._update_policy(self._step_counter)

    def update_domain_losses(self, per_sample_losses, domain_ids, *, sync_step: bool = True) -> None:
        """Accumulate detached per-sample losses grouped by true sample `domain_id`.

        Eliminates both `domain_id[0]` mixed-batch misattribution and the loss of
        the first `update_step - 1` steps per interval, with zero extra model forwards.
        """
        if per_sample_losses is None or domain_ids is None:
            return
        losses_np = (
            per_sample_losses.detach().float().cpu().numpy().reshape(-1)
            if torch.is_tensor(per_sample_losses)
            else np.asarray(per_sample_losses, dtype=np.float64).reshape(-1)
        )
        domains_np = (
            domain_ids.detach().long().cpu().numpy().reshape(-1)
            if torch.is_tensor(domain_ids)
            else np.asarray(domain_ids, dtype=np.int64).reshape(-1)
        )
        if self.reward_update_mode == "legacy_last_batch":
            if losses_np.size and domains_np.size:
                finite = np.isfinite(losses_np)
                if finite.any():
                    self.update_batch_info(float(losses_np[finite].mean()), int(domains_np[0]))
            return

        n = min(len(losses_np), len(domains_np))
        if n > 0:
            losses_np, domains_np = losses_np[:n], domains_np[:n]
            valid = np.isfinite(losses_np) & (domains_np >= 0) & (domains_np < self.k)
            if valid.any():
                v_dom = domains_np[valid]
                v_loss = losses_np[valid].astype(np.float64)
                self._pending_loss_sum += np.bincount(v_dom, weights=v_loss, minlength=self.k)
                self._pending_count += np.bincount(v_dom, minlength=self.k)

        if sync_step:
            self._flush_pending_domain_rewards()
    
    def mix(self, model, step_id: int, **kwargs) -> np.ndarray:
        """
        Compute new domain weights using ODM algorithm.
        
        Args:
            model: Current model being trained
            step_id: Current training step
            **kwargs: Must contain training batch info for reward update
            
        Returns:
            np.ndarray: Updated domain proportions
        """
        output_dir = kwargs.get('output_dir', self.output_dir)
        
        # Warmup phase: use initial proportions (while per-step EMA already observes warmup/transition losses)
        if self.reward_update_mode == "per_step_domain" and np.any(self._pending_count > 0):
            self._flush_pending_domain_rewards()

        if step_id < self.warmup_steps:
            logger.info(f"[ODMMixer] Step {step_id} (< warmup_steps={self.warmup_steps}): Using initial proportions")
            return self.initial_proportions.copy()
        if self.reward_update_mode == "per_step_domain" and np.all(self._domain_seen == 0):
            logger.info(f"[ODMMixer] Step {step_id}: no domain losses observed yet; keeping initial proportions")
            return self.initial_proportions.copy()
        
        logger.info(f"[ODMMixer] Step {step_id}: Updating domain weights with ODM (mode={self.reward_update_mode})")
        
        # Legacy single-batch mode: update reward only from the last recorded batch
        if self.reward_update_mode == "legacy_last_batch" and self.prev_batch_info is not None:
            prev_loss = self.prev_batch_info.get('loss')
            prev_domain_id = self.prev_batch_info.get('domain_id')
            
            if prev_loss is not None and prev_domain_id is not None:
                self._update_reward_from_batch(prev_loss, prev_domain_id)
                domain_name = self.mixture_manager.names[prev_domain_id]
                logger.info(f"[ODMMixer] Updated reward for '{domain_name}': "
                           f"loss={prev_loss:.4f}, R̂={self.estimated_rewards[prev_domain_id]:.4f}")
        
        # Update policy using Exp3 (`t` is total steps observed so step=22 already exploits warmup rewards)
        effective_t = max(1, self._step_counter if self.reward_update_mode == "per_step_domain" else step_id)
        self._update_policy(effective_t)
        
        # Validate and normalize
        if np.any(~np.isfinite(self.domain_weights)):
            logger.error(f"[ODMMixer] Invalid domain weights, falling back to initial proportions")
            return self.initial_proportions.copy()

        self.domain_weights = np.maximum(self.domain_weights, 0)
        self.domain_weights = self.domain_weights / np.sum(self.domain_weights)

        # Log results
        logger.info(f"[ODMMixer] ε_t={self.exploration_rate:.6f}")
        logger.info(f"[ODMMixer] Updated domain weights:")
        for i, name in enumerate(self.mixture_manager.names):
            logger.info(
                f"  {name}: {self.domain_weights[i]:.4f} "
                f"(R̂={self.estimated_rewards[i]:.4f}, updates={int(self._domain_seen[i])})"
            )
        
        # Save weights
        if output_dir is not None:
            self.save_weights_to_jsonl(output_dir, step_id)
        
        return self.domain_weights.copy()
    
    def update_batch_info(self, batch_loss, domain_id):
        """
        Backward-compatible scalar batch feedback hook.

        In `per_step_domain` mode, updates that domain's EMA immediately if
        `update_domain_losses` was not already used; in `legacy_last_batch`
        mode, stores only the latest batch until `mix()` runs.
        """
        if self.reward_update_mode == "per_step_domain":
            if batch_loss is not None and domain_id is not None:
                self.update_domain_losses([float(batch_loss)], [int(domain_id)], sync_step=True)
            return
        self.prev_batch_info = {
            'loss': batch_loss,
            'domain_id': domain_id
        }
    
    def save_weights_to_jsonl(self, output_dir, step_id):
        """Save domain weights to JSONL file (append mode, one line per update)."""
        if self.accelerator is not None and not self.accelerator.is_main_process:
            return
        
        try:
            import json
            import time
            
            if output_dir is None:
                return
            
            os.makedirs(output_dir, exist_ok=True)
            weights_file = os.path.join(output_dir, "odm_weights.jsonl")
            
            log_entry = {
                "step": step_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "domain_names": self.mixture_manager.names,
                "domain_weights": self.domain_weights.tolist(),
                "estimated_rewards": self.estimated_rewards.tolist(),
                "domain_updates": self._domain_seen.tolist(),
                "exploration_rate": float(self.exploration_rate),
                "alpha": self.alpha,
                "reward_update_mode": self.reward_update_mode,
            }
            
            with open(weights_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
                
        except Exception as e:
            logger.warning(f"[ODMMixer] Failed to log weights: {e}")
    
    def get_current_weights(self):
        """Get current domain weights."""
        return self.domain_weights.copy()

    def state_dict(self):
        """Export bandit state, including feedback pending the next mix call."""
        return {
            "version": 1,
            "domain_names": list(self.mixture_manager.names),
            "config": {
                "alpha": self.alpha,
                "warmup_steps": self.warmup_steps,
                "reward_scale": self.reward_scale,
                "min_exploration_rate": self.min_exploration_rate,
                "reward_update_mode": self.reward_update_mode,
            },
            "initial_proportions": self.initial_proportions.copy(),
            "domain_weights": self.domain_weights.copy(),
            "estimated_rewards": self.estimated_rewards.copy(),
            "domain_seen": self._domain_seen.copy(),
            "step_counter": int(self._step_counter),
            "pending_loss_sum": self._pending_loss_sum.copy(),
            "pending_count": self._pending_count.copy(),
            "exploration_rate": float(self.exploration_rate),
            "prev_batch_info": None if self.prev_batch_info is None else dict(self.prev_batch_info),
        }

    def load_state_dict(self, state):
        """Restore without consuming feedback or recomputing the policy."""
        expected = self.state_dict()
        if state.get("version") != 1:
            raise ValueError("Unsupported ODM checkpoint schema")
        if state.get("domain_names") != expected["domain_names"]:
            raise ValueError("ODM checkpoint domain names/order differ")
        saved_cfg = dict(state.get("config") or {})
        saved_cfg.setdefault("reward_update_mode", self.reward_update_mode)
        if saved_cfg != expected["config"]:
            raise ValueError("ODM checkpoint configuration differs")

        def vector(name, probability=False):
            value = np.asarray(state[name], dtype=np.float64).copy()
            if value.shape != (self.k,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid ODM checkpoint {name}")
            if probability and ((value < 0).any() or not np.isclose(value.sum(), 1.0)):
                raise ValueError(f"Invalid ODM checkpoint {name}: expected probabilities")
            return value

        initial = vector("initial_proportions", probability=True)
        if not np.array_equal(initial, self.initial_proportions):
            raise ValueError("ODM checkpoint initial proportions differ")
        weights = vector("domain_weights", probability=True)
        rewards = vector("estimated_rewards")
        seen = (
            np.asarray(state["domain_seen"], dtype=np.int64).copy()
            if "domain_seen" in state
            else np.zeros(self.k, dtype=np.int64)
        )
        pending_sum = (
            vector("pending_loss_sum") if "pending_loss_sum" in state else np.zeros(self.k, dtype=np.float64)
        )
        pending_cnt = (
            vector("pending_count") if "pending_count" in state else np.zeros(self.k, dtype=np.float64)
        )
        if seen.shape != (self.k,) or (seen < 0).any():
            raise ValueError("Invalid ODM checkpoint domain_seen")
        exploration = float(state["exploration_rate"])
        if not np.isfinite(exploration) or exploration < 0:
            raise ValueError("Invalid ODM checkpoint exploration_rate")
        pending = state["prev_batch_info"]
        if pending is not None:
            if not isinstance(pending, dict) or set(pending) != {"loss", "domain_id"}:
                raise ValueError("Invalid ODM checkpoint prev_batch_info")
            domain = pending["domain_id"]
            if domain is not None and (type(domain) is not int or not 0 <= domain < self.k):
                raise ValueError("Invalid ODM checkpoint feedback domain_id")
            # Nonfinite loss is legal pending feedback: the existing reward
            # update skips it. Preserve that behavior on resume too.
            pending = {"loss": None if pending["loss"] is None else float(pending["loss"]), "domain_id": domain}

        # Commit only after the complete state has passed validation.
        self.initial_proportions = initial
        self.domain_weights = weights
        self.estimated_rewards = rewards
        self._domain_seen = seen
        self._step_counter = int(state.get("step_counter", 0))
        self._pending_loss_sum = pending_sum
        self._pending_count = pending_cnt
        self.exploration_rate = exploration
        self.prev_batch_info = pending
