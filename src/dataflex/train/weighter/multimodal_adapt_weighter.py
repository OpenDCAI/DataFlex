"""多模态 ADAPT 重加权: 训练样本与 anchor 集的表征相似度。

参考 ADAPT (ICLR2026): Rethinking Data Curation in LLM Training.
信号不是 loss，而是 sigmoid(mean_cosine(训练样本, anchor 集) / tau)。

统一支持 norm_scope 四种归一化范围（与 MultimodalLoss / MultimodalDeltaloss 对齐）：
  - interval（默认）：在每个更新区间边界刷新 anchor 后，仅对下一轮即将训练的样本子集（如 3%）
    计算原始权重并归一到均值 1，训练步内直接按 idx 查表（无微批次重复前向，也不受单 batch 难易偏置影响）
  - pool：对全量训练集计算并归一到均值 1
  - batch：在当前训练 batch 内跨卡归一到均值 1（旧版 weight_norm="mean1" 行为）
  - none：不做归一化，保留原文 sigmoid 绝对值（旧版 weight_norm="none" 行为）
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from dataflex.core.registry import register_weighter
from dataflex.train.data.loader import split_batch
from dataflex.utils.logging import logger
from dataflex.utils.multimodal_scoring import move_to_device
from .base_weighter import (
    IGNORE_INDEX,
    IndexedSubsetDataset,
    IndexedWeightLifecycle,
    Weighter,
    component_context,
    sample_keys,
    scoring_mode,
)


ADAPT_MODES = ("unified", "reproduce", "custom")


class _AnchorDataset(Dataset):
    """让 DataLoader 能逐条取 anchor 样本（data_collator 会做多模态 batch 组装）。"""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]


@register_weighter("multimodal_adapt")
class MultimodalAdaptWeighter(IndexedWeightLifecycle, Weighter):
    """多模态 ADAPT 重加权。"""

    def __init__(
        self,
        dataset=None,
        eval_dataset=None,
        accelerator=None,
        data_collator=None,
        mode: Optional[str] = None,
        tau: float = 1.0,
        refresh_interval: Optional[int] = None,
        anchor_batch_size: int = 8,
        score_batch_size: Optional[int] = None,
        score_num_workers: int = 4,
        clip: Optional[float] = None,
        pool: str = "all",
        weight_norm: str = "mean1",
        norm_scope: Optional[str] = None,
        loss_reduction: str = "sample",
        image_token_id: Optional[int] = None,
        cache_dir: Optional[str] = None,
        eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if eval_dataset is None:
            raise ValueError("MultimodalAdaptWeighter requires eval_dataset as the anchor set.")
        if data_collator is None:
            raise ValueError("MultimodalAdaptWeighter requires data_collator.")
        if pool not in ("all", "text", "answer"):
            raise ValueError(f"pool must be one of all/text/answer, got '{pool}'")
        if weight_norm not in ("mean1", "none"):
            raise ValueError(f"weight_norm must be 'mean1' or 'none', got '{weight_norm}'")

        reproduce_scope = "none" if weight_norm == "none" else "batch"
        unified_scope = "none" if weight_norm == "none" else ("interval" if dataset is not None else "batch")
        if mode is None:
            resolved_mode = "custom" if norm_scope is not None else "unified"
        else:
            resolved_mode = str(mode).lower()
            if resolved_mode not in ADAPT_MODES:
                raise ValueError(f"mode must be one of {ADAPT_MODES}, got '{mode}'")

        if resolved_mode == "reproduce":
            resolved_scope = reproduce_scope
            resolved_interval = int(50 if refresh_interval is None else refresh_interval)
        elif resolved_mode == "unified":
            resolved_scope = unified_scope
            resolved_interval = int(142 if refresh_interval is None else refresh_interval)
        else:
            resolved_scope = self.validate_norm_scope(norm_scope or unified_scope)
            resolved_interval = int(142 if refresh_interval is None else refresh_interval)

        if weight_norm == "none" and resolved_scope != "none":
            resolved_scope = "none"

        self.dataset = dataset
        self.eval_dataset = eval_dataset
        self.accelerator = accelerator
        self.data_collator = data_collator
        self.mode = resolved_mode
        self.tau = float(tau)
        self.refresh_interval = resolved_interval
        self.anchor_batch_size = int(anchor_batch_size)
        self.score_batch_size = int(score_batch_size or anchor_batch_size)
        self.score_num_workers = int(score_num_workers)
        self.clip = clip
        self.pool = pool
        self.weight_norm = weight_norm
        self.norm_scope = resolved_scope
        self.loss_reduction = loss_reduction
        self.image_token_id = image_token_id
        self.cache_dir = cache_dir
        self.eps = float(eps)

        self.anchor_emb = None
        self.W = None
        self._weight_map = {}
        self._last_refresh_step = -1
        self._order = None
        logger.info(
            f"[MultimodalAdapt] mode={self.mode}, tau={tau}, refresh={self.refresh_interval}, pool={pool}, "
            f"norm_scope={self.norm_scope}, weight_norm={weight_norm}, anchors={len(eval_dataset)}"
        )

    def _pool_mask(self, batch):
        """返回参与池化的位置 (B, L) bool。"""
        keep = batch["attention_mask"] != 0
        if self.pool == "text":
            if self.image_token_id is None:
                raise RuntimeError("pool='text' requires image_token_id.")
            keep = keep & (batch["input_ids"] != self.image_token_id)
        elif self.pool == "answer":
            keep = keep & (batch["labels"] != IGNORE_INDEX)
        return keep

    @torch.no_grad()
    def _embed(self, model, batch):
        """位置加权均值池化 + L2 归一化 → 句向量 (B, H)。"""
        model_inputs, _ = split_batch(batch)
        model_inputs.pop("labels", None)
        hidden = model(**model_inputs, output_hidden_states=True, use_cache=False).hidden_states[-1]
        keep = self._pool_mask(batch)[:, :hidden.size(1)].to(hidden.dtype)
        pos = torch.arange(1, hidden.size(1) + 1, device=hidden.device, dtype=hidden.dtype) * keep
        w = pos / pos.sum(dim=1, keepdim=True).clamp_min(self.eps)
        phi = (w.unsqueeze(-1) * hidden).sum(dim=1)
        return phi / phi.norm(dim=-1, keepdim=True).clamp_min(self.eps)

    def _raw_weights_from_batch(self, model, batch) -> torch.Tensor:
        phi = self._embed(model, batch)
        anchor = self.anchor_emb.to(device=phi.device, dtype=phi.dtype)
        score = (phi @ anchor.t()).mean(dim=1)
        weights = torch.sigmoid(score / max(self.tau, self.eps))
        if self.clip is not None:
            weights = weights.clamp(max=self.clip)
        return weights.float()

    @torch.no_grad()
    def _refresh_anchors(self, model):
        """用当前模型重算 anchor 集的句向量。"""
        loader = DataLoader(
            _AnchorDataset(self.eval_dataset),
            batch_size=self.anchor_batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
        )
        device = next(model.parameters()).device
        embs = []
        for b in loader:
            b = move_to_device(b, device)
            embs.append(self._embed(model, b))
        self.anchor_emb = torch.cat(embs, dim=0)

    def _is_refresh_due(self, step: int) -> bool:
        origin = 0 if self.mode == "reproduce" else self.refresh_origin_step
        return (step - origin) % self.refresh_interval == 0

    def _ensure_image_token_id(self, ctx, model):
        if self.image_token_id is None and model is not None:
            core = ctx.accelerator.unwrap_model(model) if (ctx is not None and ctx.accelerator is not None) else model
            cfg = getattr(core, "config", None)
            if cfg is not None:
                self.image_token_id = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)

    def prepare(self, ctx, model):
        ctx = component_context(ctx, model=model)
        if self.refresh_interval <= 0:
            raise ValueError("refresh_interval must be positive")
        self._ensure_image_token_id(ctx, model)

        step = ctx.step_id
        due = self._is_refresh_due(step)
        use_table = self.norm_scope in ("interval", "pool") and self.dataset is not None and len(self.dataset) > 0

        if use_table:
            if self.W is None or self.anchor_emb is None or (step != self._last_refresh_step and due):
                self._uses_sample_ids = "idx" in self.dataset[0]
                with scoring_mode(model), ctx.accelerator.autocast():
                    self._refresh_anchors(model)
                    self._refresh(ctx, model, step)
                self._last_refresh_step = step
            return

        if self.anchor_emb is None or (step != self._last_refresh_step and due):
            with scoring_mode(model), ctx.accelerator.autocast():
                self._refresh_anchors(model)
            self._last_refresh_step = step
        if ctx.accelerator is not None:
            self.anchor_emb = self.anchor_emb.to(ctx.accelerator.device)

    @torch.no_grad()
    def _refresh(self, ctx, model, step):
        target_pos, ref_pos = self._resolve_target_scope(ctx)
        acc = ctx.accelerator
        n = len(self.dataset)
        order = self._get_length_order(target_pos)
        loader = DataLoader(
            IndexedSubsetDataset(self.dataset, order),
            batch_size=self.score_batch_size,
            shuffle=False,
            num_workers=self.score_num_workers,
            collate_fn=lambda items: {
                "idx": torch.tensor([it[0] for it in items], dtype=torch.long),
                "main": self.data_collator([it[1] for it in items]),
            },
        )
        loader = acc.prepare(loader)

        logger.info(
            f"[MultimodalAdapt] step {step}: scoring {len(order)}/{n} samples (norm_scope={self.norm_scope})"
        )
        idx_l, key_l, raw_l = [], [], []
        for batch in loader:
            main = batch["main"]
            raw_l.append(self._raw_weights_from_batch(model, main))
            idx_l.append(batch["idx"])
            if "idx" not in main:
                key_l.append(
                    torch.frombuffer(bytearray(b"".join(sample_keys(main))), dtype=torch.uint8)
                    .view(-1, 16)
                    .to(acc.device)
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        raw_table, valid_idx, all_keys = self._gather_scored_batches(acc, idx_l, raw_l, key_l, n)
        ref_t = torch.from_numpy(np.asarray(ref_pos, dtype=np.int64))
        valid_ref = torch.isfinite(raw_table[ref_t])
        if not valid_ref.any():
            raise ValueError("Cannot refresh ADAPT weights: no finite similarity scores in target scope")

        mean_w = raw_table[ref_t][valid_ref].mean().clamp_min(self.eps)
        w = raw_table / mean_w
        w[~torch.isfinite(w)] = 1.0
        if len(ref_t) < n:
            mask = torch.zeros(n, dtype=torch.bool)
            mask[ref_t] = True
            w[~mask] = 1.0

        self.W = w
        self._weight_map = (
            {k.tobytes(): float(self.W[i]) for k, i in zip(all_keys, valid_idx.tolist())}
            if all_keys is not None
            else {}
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            ref_w = self.W[ref_t]
            logger.info(
                f"[MultimodalAdapt] step {step} (scope={self.norm_scope}): "
                f"scored={int(valid_ref.sum())}/{len(ref_t)} (pool={n}), "
                f"raw_mean={float(mean_w):.4f}, weight [{ref_w.min():.3f}, {ref_w.max():.3f}] "
                f"(mean={ref_w.mean():.4f})"
            )
            if self.cache_dir:
                os.makedirs(self.cache_dir, exist_ok=True)
                torch.save(
                    {"step": step, "raw_weight": raw_table, "weight": self.W, "norm_scope": self.norm_scope},
                    os.path.join(self.cache_dir, f"refresh_step{step}.pt"),
                )

    def state_dict(self):
        return {
            "anchor_emb": self.anchor_emb.detach().cpu() if self.anchor_emb is not None else None,
            "weights": self.W,
            "weight_map": self._weight_map,
            "last_refresh_step": self._last_refresh_step,
            "uses_sample_ids": getattr(self, "_uses_sample_ids", False),
            "image_token_id": self.image_token_id,
            "mode": self.mode,
            "norm_scope": self.norm_scope,
        }

    def load_state_dict(self, state):
        if "mode" in state and state["mode"] != self.mode:
            raise ValueError("Checkpoint mode does not match MultimodalAdaptWeighter configuration")
        if "norm_scope" in state and state["norm_scope"] != self.norm_scope:
            raise ValueError("Checkpoint norm_scope does not match MultimodalAdaptWeighter configuration")
        anchors = state["anchor_emb"]
        if anchors is not None and (
            anchors.ndim != 2 or len(anchors) != len(self.eval_dataset) or not torch.isfinite(anchors).all()
        ):
            raise ValueError("Checkpoint anchors do not match the anchor dataset")
        weights = state.get("weights")
        if weights is not None:
            if self.dataset is None or weights.shape != (len(self.dataset),) or not torch.isfinite(weights).all():
                raise ValueError("Checkpoint weights do not match the training dataset")
            weights = weights.detach().cpu().clone()
        self.anchor_emb = anchors
        self.W = weights
        self._weight_map = dict(state.get("weight_map", {}))
        self._last_refresh_step = int(state["last_refresh_step"])
        self._uses_sample_ids = bool(state.get("uses_sample_ids", False))
        self.image_token_id = state["image_token_id"]

    def get_sample_weights(self, losses, *, ctx=None, model=None, inputs=None):
        if (not torch.is_tensor(losses)) or losses.dim() == 0:
            return None
        losses = losses.view(-1)
        if self.W is not None and self.norm_scope in ("interval", "pool"):
            w = self._batch_weights(inputs, losses, sample_keys)
            return self._apply_loss_reduction_weights(w, losses, inputs)

        ctx_obj = component_context(ctx, model=model, batch=inputs) if ctx is not None else None
        if self.anchor_emb is None:
            raise RuntimeError("Anchors are uninitialized; call prepare() before the training forward")
        with scoring_mode(model):
            raw_w = self._raw_weights_from_batch(model, inputs).detach().to(losses.dtype)
        w = self._normalize_batch_weights(raw_w, self.norm_scope, eps=self.eps)
        if ctx_obj and ctx_obj.accelerator is not None and ctx_obj.accelerator.is_main_process:
            logger.info(
                f"[MultimodalAdapt] weights first={float(w[0]):.4f}, batch mean={float(w.mean()):.4f}"
            )
        return self._apply_loss_reduction_weights(w, losses, inputs)

    def get_weighted_loss(self, losses, *, ctx=None, model=None, inputs=None):
        if (not torch.is_tensor(losses)) or losses.dim() == 0:
            return losses
        losses = losses.view(-1)
        w = self.get_sample_weights(losses, ctx=ctx, model=model, inputs=inputs)
        if self.norm_scope == "none" and self.weight_norm == "none":
            return torch.sum(w * losses)
        return torch.mean(w * losses)
