from abc import ABC, abstractmethod
from contextlib import contextmanager
import hashlib
from typing import Any, Optional, Sequence, Union

import numpy as np
from torch import nn
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

IGNORE_INDEX = -100
NORM_SCOPES = ("interval", "pool", "batch", "none")


def sample_keys(batch) -> list[bytes]:
    """16-byte digest per row from unpadded input_ids (+ per-sample pixel_values)."""
    ids, am = batch["input_ids"], batch.get("attention_mask")
    pv = batch.get("pixel_values")
    per_sample_img = pv is not None and pv.dim() == 4 and pv.size(0) == ids.size(0)
    keys = []
    for i in range(ids.size(0)):
        h = hashlib.blake2b(digest_size=16)
        row = ids[i][am[i].bool()] if am is not None else ids[i]
        h.update(row.long().detach().cpu().numpy().tobytes())
        if per_sample_img:
            h.update(pv[i].detach().to(torch.bfloat16).view(torch.int16).cpu().numpy().tobytes())
        keys.append(h.digest())
    return keys


class IndexedSubsetDataset(Dataset):
    """Yield `(dataset_idx, row)` for an ordered list of dataset positions."""

    def __init__(self, dataset, order: Sequence[int]):
        self.dataset = dataset
        self.order = list(order)

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int):
        idx = self.order[i]
        return idx, self.dataset[idx]


class Weighter(ABC):
    """
    Abstract base class for data weighting, defining the basic interface and common functionality.
    """
    
    def __init__(self, **kwargs):
        """
        Base class constructor
        
        Args:
            **kwargs: Subclass-specific parameters
        """
        # Subclasses can define common initialization logic here
        pass

    def prepare(self, ctx, model):
        """Refresh optional component state before the training forward."""
        return None
    
    def _per_sample_loss_from_logits(self, logits, labels, ignore_index: int = -100):
        """
        Calculate the per-sample loss from logits and labels
        
        Args:
            logits: Model output logits
            labels: True labels
            ignore_index: Ignored label index
            
        Returns:
            torch.Tensor: The per-sample loss (B,)
        """
        shift_logits = logits[..., :-1, :]
        if shift_logits.dtype in (torch.float16, torch.bfloat16):
            shift_logits = shift_logits.float()
        shift_logits = shift_logits.contiguous()
        shift_labels = labels[..., 1:].contiguous()
        num_active = (shift_labels != ignore_index).sum(dim=1)  # (B,)
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        tok_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1).long()
        )
        return tok_loss.view(shift_logits.size(0), -1).sum(dim=1) / torch.clamp(num_active, min=1)
    
    @abstractmethod
    def get_weighted_loss(
        self,
        losses: torch.Tensor,
        *,
        ctx: Any = None,
        model: nn.Module | None = None,
        inputs: dict[str, Union[torch.Tensor, Any]] | None = None,
    ) -> torch.Tensor:
        """
        Core weighting method, subclasses must implement this method
        
        Args:
            losses: Per-sample loss on this card (B,)
            ctx: Trainer context, can get global_step information
            model: Current model
            inputs: Input data
            
        Returns:
            torch.Tensor: The weighted total loss (scalar)
        """
        pass
    
    def training_step(self, ctx, model, inputs, num_items_in_batch=None, use_weighter=False):
        """
        Execute the training step, including forward propagation, loss calculation, weighting, and backpropagation
        
        Args:
            ctx: Trainer context
            model: Model
            inputs: Input data
            num_items_in_batch: Number of samples in the batch
            use_weighter: Whether to use the weighter
            
        Returns:
            The loss value for this step
        """
        from dataflex.train.data.loader import split_batch
        from dataflex.utils.logging import logger
        from transformers.utils import is_apex_available
        from accelerate.utils import DistributedType

        if use_weighter:
            self.prepare(component_context(ctx, model=model, batch=inputs), model)
        
        model.train()
        if hasattr(ctx.optimizer, "train") and callable(ctx.optimizer.train):
            ctx.optimizer.train()

        inputs = ctx._prepare_inputs(inputs)
        model_inputs, metadata = split_batch(inputs)

        # Save a copy of labels (to prevent them from being popped in some implementations)
        labels_for_weighter = model_inputs.get("labels", None)

        with ctx.compute_loss_context_manager():
            # Key: get the outputs without forwarding LEGO/WeightTrainer row metadata to model.forward
            loss, outputs = ctx.compute_loss(
                model, model_inputs, num_items_in_batch=num_items_in_batch, return_outputs=True
            )

        # Whether the model's scalar loss really got replaced by our own per-sample one.
        # If it did, the model's per-token normalization no longer applies and this
        # method has to do the gradient accumulation scaling itself.
        reweighted = False

        if use_weighter:
            # 1) If compute_loss already returned a (B,) vector, use it directly
            if torch.is_tensor(loss) and loss.dim() == 1:
                per_sample = loss
            else:
                # 2) Otherwise, calculate the per-sample loss from logits and labels (no need for second forward pass)
                logits = getattr(outputs, "logits", None) if outputs is not None else None
                labels = model_inputs.get("labels", None)
                if labels is None:
                    labels = labels_for_weighter
                per_sample = None
                if logits is not None and labels is not None:
                    per_sample = self._per_sample_loss_from_logits(logits, labels)

            if per_sample is not None:
                # Log only from the main process
                if ctx.args.local_rank in [-1, 0]:
                    ps = per_sample.detach().float().cpu().view(-1)[0]
                    logger.info(f"[Dataflex] Before weighting per-sample (first sample): {ps}")
                weight_inputs = {**model_inputs, **metadata}
                if "labels" not in weight_inputs and labels_for_weighter is not None:
                    weight_inputs["labels"] = labels_for_weighter
                # Distributed weighting
                with ctx.compute_loss_context_manager():
                    loss = self.get_weighted_loss(per_sample, ctx=ctx, model=model, inputs=weight_inputs)
                reweighted = True
                if ctx.args.local_rank in [-1, 0]:
                    logger.info(f"[Dataflex] After weighting (first sample): {float(loss.detach().cpu())}")
            else:
                if ctx.args.local_rank in [-1, 0]:
                    logger.info("[Dataflex] Could not form per-sample losses; fallback to scalar loss (no reweight).")

        del inputs, model_inputs, metadata

        if ctx.args.torch_empty_cache_steps is not None and ctx.state.global_step % ctx.args.torch_empty_cache_steps == 0:
            ctx._empty_cache()

        kwargs = {}
        if ctx.args.n_gpu > 1:
            loss = loss.mean()

        if getattr(ctx, "use_apex", False):
            if is_apex_available():
                from apex import amp
                with amp.scale_loss(loss, ctx.optimizer) as scaled_loss:
                    scaled_loss.backward()
        else:
            # Gradient accumulation scaling, aligned with upstream Trainer.training_step.
            #
            # Upstream's rule: skip the division when the model already normalized by
            # num_items_in_batch, otherwise divide by the group's *actual* micro-batch
            # count. This used to divide unconditionally, and by the static
            # args.gradient_accumulation_steps, so an already-normalized loss got
            # divided twice and a short final group got divided too much.
            #
            # Reweighting is a third case: the per-sample loss is recomputed here from
            # logits, so the model's normalization does not apply and we must scale.
            if reweighted or (
                (not getattr(ctx, "model_accepts_loss_kwargs", False) or num_items_in_batch is None)
                and getattr(ctx, "compute_loss_func", None) is None
            ):
                loss = loss / getattr(
                    ctx, "current_gradient_accumulation_steps", ctx.args.gradient_accumulation_steps
                )
            if ctx.accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs["scale_wrt_gas"] = False
            ctx.accelerator.backward(loss, **kwargs)

        return loss.detach()


def component_context(ctx, *, model=None, batch=None):
    if hasattr(ctx, "step_id"):
        return ctx
    # Lazy import: importing LEGO also registers the component families.
    from dataflex.train.lego.context import PlanContext

    return PlanContext.from_trainer(ctx, model=model, batch=batch)


@contextmanager
def scoring_mode(model):
    """Restore even mixed submodule training modes after scoring or an error."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


class IndexedWeightLifecycle:
    """Periodic interval/pool refresh, followed by O(1) lookup in processed-row space.

    Supports unified `norm_scope` across multimodal weighters:
      - ``"interval"`` (default): score and normalize strictly over the upcoming
        training interval (`ctx.active_indices`, e.g. 3% per update), avoiding
        wasted forward passes on the remaining 97% of the candidate pool.
      - ``"pool"``: score and normalize over all `len(dataset)` rows (100%).
      - ``"batch"``: compute and normalize weights online per training batch.
      - ``"none"``: compute raw weights without mean-1 normalization.
    """

    refresh_origin_step = 0
    norm_scope = "interval"

    @staticmethod
    def validate_norm_scope(norm_scope: str) -> str:
        scope = str(norm_scope).lower()
        if scope not in NORM_SCOPES:
            raise ValueError(f"norm_scope must be one of {NORM_SCOPES}, got '{norm_scope}'")
        return scope

    def _is_refresh_due(self, step: int) -> bool:
        return (step - self.refresh_origin_step) % self.refresh_interval == 0

    def set_score_source(self, source):
        """LEGO supplies raw scores; standalone weighters retain their scorer."""
        self._score_source = source

    def _resolve_target_scope(self, ctx) -> tuple[np.ndarray, np.ndarray]:
        """Return `(unique_positions_to_score, reference_positions_for_norm)`."""
        from dataflex.utils.logging import logger

        n = len(self.dataset)
        if self.norm_scope == "interval":
            active = getattr(ctx, "active_indices", None) if ctx is not None else None
            if active is not None and len(active) > 0:
                ref = np.asarray(active, dtype=np.int64).reshape(-1)
                if (ref < 0).any() or (ref >= n).any():
                    raise ValueError("active_indices out of bounds for weighter dataset")
                unique = np.unique(ref)
                return unique, ref
            if not getattr(self, "_warned_missing_interval", False):
                logger.info(
                    f"[{type(self).__name__}] norm_scope='interval' has no active_indices "
                    f"(unscheduled run); falling back to full pool ({n} samples)."
                )
                self._warned_missing_interval = True
        full = np.arange(n, dtype=np.int64)
        return full, full

    def _source_scores(self, metric: str, positions: Optional[Sequence[int]] = None) -> Optional[torch.Tensor]:
        source = getattr(self, "_score_source", None)
        if source is None:
            return None
        n = len(self.dataset)
        if positions is None:
            vals = torch.as_tensor(source(range(n), metric=metric), dtype=torch.float32)
            if vals.shape != (n,):
                raise ValueError("Score source does not match the global weight table")
            return vals
        pos = np.asarray(positions, dtype=np.int64).reshape(-1)
        vals = torch.as_tensor(source(pos.tolist(), metric=metric), dtype=torch.float32)
        if vals.shape != (len(pos),):
            raise ValueError("Score source output length does not match requested positions")
        out = torch.full((n,), float("nan"), dtype=torch.float32)
        out[torch.from_numpy(pos)] = vals
        return out

    def prepare(self, ctx, model):
        ctx = component_context(ctx, model=model)
        if self.refresh_interval <= 0:
            raise ValueError("refresh_interval must be positive")
        if self.norm_scope in ("batch", "none"):
            return
        step = ctx.step_id
        due = self._is_refresh_due(step)
        if self.W is None or (step != self._last_refresh_step and due):
            if self.dataset is None or not len(self.dataset):
                raise ValueError("Cannot refresh weights on an empty training dataset")
            self._uses_sample_ids = "idx" in self.dataset[0]
            with scoring_mode(model), ctx.accelerator.autocast():
                self._refresh(ctx, model, step)
            self._last_refresh_step = step

    def _batch_weights(self, inputs, losses, key_fn=sample_keys):
        if self.W is None:
            raise RuntimeError("Weights are uninitialized; call prepare() before the training forward")
        if inputs is not None and "idx" in inputs:
            indices = torch.as_tensor(inputs["idx"], dtype=torch.long).detach().cpu().view(-1)
            if len(indices) != losses.numel() or (indices < 0).any() or (indices >= len(self.W)).any():
                raise ValueError("Batch idx does not match the global weight table")
            return self.W[indices].to(device=losses.device, dtype=losses.dtype)
        # Compatibility for standalone WeightTrainer datasets without row IDs.
        if getattr(self, "_uses_sample_ids", False):
            raise ValueError("Batch idx is required for weights scored in global sample-ID space")
        return torch.tensor(
            [self._weight_map.get(k, 1.0) for k in key_fn(inputs)], dtype=losses.dtype, device=losses.device
        )

    def _apply_loss_reduction_weights(self, w: torch.Tensor, losses: torch.Tensor, inputs) -> torch.Tensor:
        """Fold optional token-count weighting into per-sample multipliers.

        Ensures `(get_sample_weights(...) * losses).mean()` equals the exact
        token-reduced loss `sum_i(w_i * n_i * l_i) / sum_j(n_j)` when
        `loss_reduction == "token"`.
        """
        if getattr(self, "loss_reduction", "sample") == "token" and inputs is not None and "labels" in inputs:
            n = (inputs["labels"][..., 1:] != IGNORE_INDEX).sum(dim=1).to(dtype=losses.dtype, device=losses.device)
            scale = losses.numel() * n / n.sum().clamp_min(1)
            return w * scale
        return w

    @staticmethod
    def _normalize_batch_weights(raw_weights: torch.Tensor, norm_scope: str, eps: float = 1e-8) -> torch.Tensor:
        if norm_scope == "none":
            return raw_weights
        if dist.is_available() and dist.is_initialized():
            stat = torch.stack([
                raw_weights.sum(),
                torch.tensor(float(raw_weights.numel()), device=raw_weights.device, dtype=raw_weights.dtype),
            ])
            dist.all_reduce(stat, op=dist.ReduceOp.SUM)
            mean_w = stat[0] / stat[1].clamp_min(1)
        else:
            mean_w = raw_weights.mean()
        return raw_weights / mean_w.clamp_min(eps)

    def _score_to_weight_table(
        self,
        score: torch.Tensor,
        ref_positions: np.ndarray,
        *,
        delta: float,
        r: float,
        clip_quantile: float,
    ) -> torch.Tensor:
        """Map raw loss/delta-loss scores to global table `W`, normalized over `ref_positions`."""
        n = len(score)
        ref_t = torch.from_numpy(np.asarray(ref_positions, dtype=np.int64))
        ref_scores = score[ref_t]
        valid_ref = torch.isfinite(ref_scores)
        if not valid_ref.any():
            raise ValueError("Cannot refresh weights: no finite answer-token losses in target scope")

        lo = torch.quantile(ref_scores[valid_ref], clip_quantile).item()
        hi = torch.quantile(ref_scores[valid_ref], 1.0 - clip_quantile).item()
        denom = max(hi - lo, 1e-6)

        valid_all = torch.isfinite(score)
        s = score.clone().clamp(lo, hi)
        x = 2.0 * delta * s / denom - delta * (hi + lo) / denom
        x = torch.minimum(x + delta, delta * torch.ones_like(x))
        x_max = x[ref_t][valid_ref].max()
        raw_w = torch.exp((x - x_max) / r)

        if self.norm_scope != "none":
            mean_w = raw_w[ref_t][valid_ref].mean().clamp_min(1e-12)
            w = raw_w / mean_w
        else:
            w = raw_w
        w[~valid_all] = 1.0
        if len(ref_t) < n:
            mask = torch.zeros(n, dtype=torch.bool)
            mask[ref_t] = True
            w[~mask] = 1.0
        return w

    def _get_length_order(self, positions: Optional[Sequence[int]] = None) -> list[int]:
        if positions is not None:
            pos = list(positions)
            if len(pos) < len(self.dataset):
                lengths = [len(self.dataset[i]["input_ids"]) for i in pos]
                order = torch.tensor(lengths).argsort(descending=True, stable=True).tolist()
                return [pos[j] for j in order]
        if self._order is None:
            # Works on both HF datasets and DomainLabeledDataset/Subset, without
            # forwarding HF .map() through a wrapper and losing ID alignment.
            lengths = [len(self.dataset[i]["input_ids"]) for i in range(len(self.dataset))]
            self._order = torch.tensor(lengths).argsort(descending=True, stable=True).tolist()
        return self._order

    def _gather_scored_batches(self, acc, idx_l, val_l, key_l, total_size: int):
        device = acc.device
        idx_t = torch.cat(idx_l) if idx_l else torch.zeros(0, dtype=torch.long, device=device)
        val_t = torch.cat(val_l).float() if val_l else torch.zeros(0, dtype=torch.float32, device=device)
        idx_t = acc.pad_across_processes(idx_t, dim=0, pad_index=-1)
        val_t = acc.pad_across_processes(val_t, dim=0, pad_index=float("nan"))
        all_idx = acc.gather(idx_t).cpu()
        all_vals = acc.gather(val_t).float().cpu()

        all_keys = None
        if key_l:
            key_t = torch.cat(key_l)
            key_t = acc.pad_across_processes(key_t, dim=0, pad_index=0)
            all_keys = acc.gather(key_t).cpu().numpy()

        valid_mask = all_idx >= 0
        valid_idx = all_idx[valid_mask]
        valid_vals = all_vals[valid_mask]
        if all_keys is not None:
            all_keys = all_keys[valid_mask.numpy()]

        out = torch.full((total_size,), float("nan"), dtype=torch.float32)
        seen = set()
        for pos, val in zip(valid_idx.tolist(), valid_vals.tolist()):
            if pos not in seen:
                seen.add(pos)
                out[pos] = val
        return out, valid_idx, all_keys

    def state_dict(self):
        return {
            "weights": self.W,
            "last_refresh_step": self._last_refresh_step,
            "weight_map": self._weight_map,
            "uses_sample_ids": getattr(self, "_uses_sample_ids", False),
            "norm_scope": self.norm_scope,
        }

    def load_state_dict(self, state):
        if "norm_scope" in state and state["norm_scope"] != self.norm_scope:
            raise ValueError("Checkpoint norm_scope does not match the weighter configuration")
        weights = state["weights"]
        if weights is not None:
            if weights.shape != (len(self.dataset),) or not torch.isfinite(weights).all():
                raise ValueError("Checkpoint weights do not match the training dataset")
            weights = weights.detach().cpu().clone()
        self.W = weights
        self._weight_map = dict(state["weight_map"])
        self._last_refresh_step = int(state["last_refresh_step"])
        self._uses_sample_ids = bool(state["uses_sample_ids"])
