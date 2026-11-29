"""多模态 DeltaLoss 重加权: s = L(R|Q) − L(R|Q,I)，两次前向。

每 refresh_interval 步，默认仅对下一轮即将训练的样本子集（如 3%）做两次前向：
  - 有图：原样输入 → L(R|Q,I)
  - 无图：删掉视觉 token → L(R|Q)
delta = L(R|Q) − L(R|Q,I)，加了图之后 loss 降得越多的样本权重越大。

支持 norm_scope="interval"（默认，3% 区间归一）/ "pool"（100% 全池）/ "batch" / "none"。
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataflex.core.registry import register_weighter
from dataflex.train.data.loader import split_batch
from dataflex.utils.logging import logger
from dataflex.utils.multimodal_scoring import strip_vision_tokens, vision_token_ids
from .base_weighter import (
    IGNORE_INDEX,
    IndexedSubsetDataset,
    IndexedWeightLifecycle,
    Weighter,
    component_context,
    sample_keys,
    scoring_mode,
)


@register_weighter("multimodal_deltaloss")
class MultimodalDeltalossWeighter(IndexedWeightLifecycle, Weighter):
    """多模态 DeltaLoss 重加权。"""

    def __init__(
        self,
        dataset=None,
        data_collator=None,
        accelerator=None,
        refresh_interval: int = 142,
        delta: float = 1.0,
        r: float = 1.0,
        clip_quantile: float = 0.01,
        score_batch_size: int = 8,
        score_num_workers: int = 4,
        loss_reduction: str = "sample",
        norm_scope: str = "interval",
        cache_dir: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.norm_scope = self.validate_norm_scope(norm_scope)
        if self.norm_scope in ("interval", "pool") and (dataset is None or data_collator is None):
            raise ValueError(
                "MultimodalDeltalossWeighter requires dataset and data_collator for interval/pool scoring."
            )
        self.dataset = dataset
        self.data_collator = data_collator
        self.accelerator = accelerator
        self.refresh_interval = int(refresh_interval)
        self.delta = float(delta)
        self.r = float(r)
        self.clip_quantile = float(clip_quantile)
        self.score_batch_size = int(score_batch_size)
        self.score_num_workers = int(score_num_workers)
        self.loss_reduction = loss_reduction
        self.cache_dir = cache_dir

        self.W = None
        self._weight_map = {}
        self._last_refresh_step = -1
        self._order = None
        self._vision_ids = None
        logger.info(
            f"[MultimodalDeltaloss] refresh_interval={self.refresh_interval}, "
            f"delta={delta}, r={r}, norm_scope={self.norm_scope}"
        )

    def _ensure_vision_ids(self, model, ctx=None):
        if self._vision_ids is None and model is not None:
            core = ctx.accelerator.unwrap_model(model) if (ctx is not None and ctx.accelerator is not None) else model
            self._vision_ids = vision_token_ids(core.config)

    def _batch_score_to_weights(self, scores: torch.Tensor) -> torch.Tensor:
        device = scores.device
        dtype = scores.dtype
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            rank = dist.get_rank()
            bufs = [torch.zeros_like(scores) for _ in range(world)]
            dist.all_gather(bufs, scores.detach())
            gathered = torch.cat(bufs, dim=0).float()
        else:
            rank = 0
            gathered = scores.detach().float()

        valid = torch.isfinite(gathered)
        if not valid.any():
            return torch.ones_like(scores)
        lo = torch.quantile(gathered[valid], self.clip_quantile).item()
        hi = torch.quantile(gathered[valid], 1.0 - self.clip_quantile).item()
        denom = max(hi - lo, 1e-6)
        s = gathered.clamp(lo, hi)
        x = 2.0 * self.delta * s / denom - self.delta * (hi + lo) / denom
        x = torch.minimum(x + self.delta, self.delta * torch.ones_like(x))
        w = torch.exp((x - x[valid].max()) / self.r)
        if self.norm_scope == "batch":
            w = w / w[valid].mean().clamp_min(1e-12)
        w[~valid] = 1.0
        bsz = scores.numel()
        return w[rank * bsz : (rank + 1) * bsz].to(device=device, dtype=dtype)

    def get_sample_weights(self, losses, *, ctx=None, model=None, inputs=None):
        if (not torch.is_tensor(losses)) or losses.dim() == 0:
            return None
        losses = losses.view(-1)
        if self.norm_scope in ("batch", "none") and self.W is None:
            ctx_obj = component_context(ctx, model=model, batch=inputs) if ctx is not None else None
            self._ensure_vision_ids(model, ctx_obj)
            with torch.no_grad(), scoring_mode(model):
                loss_noimg = self._forward_loss(model, self._strip_vision(inputs))
                delta_scores = loss_noimg.to(losses.device, losses.dtype) - losses.detach()
                w = self._batch_score_to_weights(delta_scores)
        else:
            w = self._batch_weights(inputs, losses, sample_keys)
        return self._apply_loss_reduction_weights(w, losses, inputs)

    def get_weighted_loss(self, losses, *, ctx=None, model=None, inputs=None):
        if (not torch.is_tensor(losses)) or losses.dim() == 0:
            return losses
        losses = losses.view(-1)
        w = self.get_sample_weights(losses, ctx=ctx, model=model, inputs=inputs)
        return torch.mean(w * losses)

    @torch.no_grad()
    def _refresh(self, ctx, model, step):
        target_pos, ref_pos = self._resolve_target_scope(ctx)
        loss_full = self._source_scores("loss_full", positions=target_pos)
        if loss_full is not None:
            loss_noimg = self._source_scores("loss_no_image", positions=target_pos)
            score = loss_noimg - loss_full
            self.W = self._score_to_weight_table(
                score, ref_pos, delta=self.delta, r=self.r, clip_quantile=self.clip_quantile
            )
            self._weight_map = {}
            self._log_and_save(step, score, loss_full, loss_noimg, ref_pos)
            return

        acc = ctx.accelerator
        self._ensure_vision_ids(model, ctx)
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
            f"[MultimodalDeltaloss] step {step}: scoring {len(order)}/{n} samples (norm_scope={self.norm_scope})"
        )
        was_training = model.training
        model.eval()
        idx_l, key_l, full_l, noimg_l = [], [], [], []
        for batch in loader:
            main = batch["main"]
            full_l.append(self._forward_loss(model, main))
            noimg_l.append(self._forward_loss(model, self._strip_vision(main)))
            idx_l.append(batch["idx"])
            if "idx" not in main:
                key_l.append(
                    torch.frombuffer(bytearray(b"".join(sample_keys(main))), dtype=torch.uint8)
                    .view(-1, 16)
                    .to(acc.device)
                )
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        loss_full, valid_idx, all_keys = self._gather_scored_batches(acc, idx_l, full_l, key_l, n)
        loss_noimg, _, _ = self._gather_scored_batches(acc, idx_l, noimg_l, [], n)
        score = loss_noimg - loss_full

        self.W = self._score_to_weight_table(
            score, ref_pos, delta=self.delta, r=self.r, clip_quantile=self.clip_quantile
        )
        self._weight_map = (
            {k.tobytes(): float(self.W[i]) for k, i in zip(all_keys, valid_idx.tolist())}
            if all_keys is not None
            else {}
        )
        self._log_and_save(step, score, loss_full, loss_noimg, ref_pos)

    def _forward_loss(self, model, batch):
        inputs, _ = split_batch(batch)
        inputs.pop("labels", None)
        logits = model(**inputs, use_cache=False).logits
        return self._answer_loss(logits, batch["labels"])

    def _answer_loss(self, logits, labels):
        shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
        out = []
        for i in range(labels.size(0)):
            m = shift_labels[i] != IGNORE_INDEX
            if m.any():
                out.append(F.cross_entropy(shift_logits[i][m].float(), shift_labels[i][m]))
            else:
                out.append(torch.tensor(float("nan"), device=logits.device))
        return torch.stack(out)

    def _strip_vision(self, batch):
        """Delete visual tokens, using the same condition as LEGO scoring."""
        return strip_vision_tokens(batch, self._vision_ids)

    def _log_and_save(self, step, score, loss_full, loss_noimg, ref_pos):
        if not dist.is_initialized() or dist.get_rank() == 0:
            ref_t = torch.from_numpy(np.asarray(ref_pos, dtype=np.int64))
            v = torch.isfinite(score[ref_t])
            both = v & torch.isfinite(loss_full[ref_t]) & torch.isfinite(loss_noimg[ref_t])
            ref_w = self.W[ref_t]
            logger.info(
                f"[MultimodalDeltaloss] step {step} (scope={self.norm_scope}): "
                f"valid={int(v.sum())}/{len(ref_t)} (pool={len(score)}), "
                f"score mean={score[ref_t][v].mean():.4f}, "
                f"weight [{ref_w.min():.3f}, {ref_w.max():.3f}] (mean={ref_w.mean():.4f}), "
                f"L(Q,I)={loss_full[ref_t][both].mean():.4f}, L(Q)={loss_noimg[ref_t][both].mean():.4f}, "
                f"frac L(Q)>L(Q,I)={(loss_noimg[ref_t][both] > loss_full[ref_t][both]).float().mean():.3f}"
            )
            if self.cache_dir:
                os.makedirs(self.cache_dir, exist_ok=True)
                torch.save(
                    {
                        "step": step,
                        "loss_full": loss_full,
                        "loss_noimg": loss_noimg,
                        "score": score,
                        "weight": self.W,
                        "norm_scope": self.norm_scope,
                    },
                    os.path.join(self.cache_dir, f"refresh_step{step}.pt"),
                )
