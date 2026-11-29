# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dynamic re-weighting: the loss is scaled per sample, the data is not touched.

When `update_step > 0` is configured, training advances in deterministic slices
drawn from a single seeded permutation (`SeededIndexStream`) so interval-scoped
weighters know the exact upcoming sample subset (`_active_indices`) to score
and normalize over, with zero cross-interval duplicate draws. When `update_step`
is 0, the full dataset DataLoader is used directly for v1 backward compatibility.
"""

import functools
from typing import List, Optional

import numpy as np
import torch
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
from torch.utils.data import DataLoader, RandomSampler
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import has_length, seed_worker
from transformers.utils import is_datasets_available
from typing_extensions import override

# Registers the built-in weighters into REGISTRY as a side effect.
import dataflex.train.weighter  # noqa: F401
from dataflex.core.registry import REGISTRY
from dataflex.train.data.loader import SAMPLE_METADATA_KEYS, DomainLabeledDataset, MetadataCollator
from dataflex.train.hooks import DataflexTrainerMixin, SeededIndexStream, group_by_length_requested
from dataflex.utils.load_component import load_component
from dataflex.utils.logging import logger

if is_datasets_available():
    import datasets


class WeightTrainer(DataflexTrainerMixin, CustomSeq2SeqTrainer):
    def __init__(self, finetuning_args, processor=None, gen_kwargs=None, model_args=None, **kwargs):
        kwargs.pop("verify_presel_rows", None)
        kwargs.pop("domain_ids", None)
        kwargs.pop("domain_names", None)

        if gen_kwargs is None and model_args is not None:
            super().__init__(finetuning_args=finetuning_args, processor=processor, model_args=model_args, **kwargs)
        else:
            super().__init__(finetuning_args=finetuning_args, processor=processor, gen_kwargs=gen_kwargs, **kwargs)

        name = finetuning_args.component_name
        # Params of the weighter (can substitute ${output_dir})
        sel_params = load_component(
            'weighters',
            finetuning_args.components_cfg_file,
            name,
            runtime_vars={}
        )

        self._active_indices: Optional[np.ndarray] = None
        self._index_stream: Optional[SeededIndexStream] = None
        if self.train_dataset is not None and finetuning_args.update_step > 0:
            if not isinstance(self.train_dataset, DomainLabeledDataset):
                self.train_dataset = DomainLabeledDataset(
                    self.train_dataset, np.zeros(len(self.train_dataset), dtype=np.int64)
                )
            if not isinstance(self.data_collator, MetadataCollator):
                self.data_collator = MetadataCollator(self.data_collator)
            seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
            self._index_stream = SeededIndexStream(len(self.train_dataset), seed=seed)

        # Supply the runtime dependencies; static components ignore what they do not need.
        runtime = dict(
            dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            accelerator=self.accelerator,
            data_collator=self.data_collator,
        )

        self.weighter = REGISTRY.build("weighter", name, runtime=runtime, cfg=sel_params)
        self.weighter.refresh_origin_step = int(finetuning_args.warmup_step or 0)
        logger.info(f"[Dataflex] weighter={name}, params={sel_params}")
        logger.info("[Dataflex] WeightTrainer initialized")

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    @property
    def _total_train_batch_size(self) -> int:
        return self.get_total_train_batch_size(self.args)

    @property
    def _warmup_samples(self) -> int:
        return self._total_train_batch_size * self.finetuning_args.warmup_step

    @property
    def _interval_samples(self) -> int:
        return self._total_train_batch_size * self.finetuning_args.update_step

    @override
    def dataflex_step_budget(self) -> Optional[int]:
        fa = self.finetuning_args
        if fa.train_step > 0:
            if self.args.num_train_epochs != 1:
                logger.warning("[Dataflex] train_step is set; num_train_epochs will be ignored.")
            return fa.train_step
        if fa.update_step > 0 and fa.update_times > 0:
            stage_steps = max(1, fa.warmup_step + fa.update_step * fa.update_times)
            return int(np.ceil(self.args.num_train_epochs * stage_steps))
        return None

    @override
    def dataflex_initial_indices(self) -> Optional[List[int]]:
        fa = self.finetuning_args
        if fa.update_step <= 0 or self._index_stream is None:
            return None
        count = self._warmup_samples if fa.warmup_step > 0 else self._interval_samples
        indices = self._index_stream.take(count)
        self._active_indices = np.asarray(indices, dtype=np.int64)
        logger.info(
            f"[Dataflex][WeightTrainer] initial slice: {len(indices)} samples from seeded permutation"
        )
        return indices

    @override
    def dataflex_next_indices(self, model, step_id: int) -> Optional[List[int]]:
        fa = self.finetuning_args
        if fa.update_step <= 0 or self._index_stream is None:
            return None
        if step_id >= self.state.max_steps or step_id == 0:
            return None

        at_boundary = step_id == fa.warmup_step or (
            step_id > fa.warmup_step and (step_id - fa.warmup_step) % fa.update_step == 0
        )
        if not at_boundary:
            return None

        self.accelerator.wait_for_everyone()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        indices = self._index_stream.take(self._interval_samples)
        self._active_indices = np.asarray(indices, dtype=np.int64)
        self._stage_seed = int(
            (self.args.data_seed if self.args.data_seed is not None else self.args.seed) + step_id
        )
        if self.accelerator.is_main_process:
            logger.info(
                f"[Dataflex][WeightTrainer] step {step_id}: opened next interval slice ({len(indices)} samples)"
            )
        return indices

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        if not isinstance(self.data_collator, MetadataCollator):
            return
        self._signature_columns = list(dict.fromkeys([
            *self._signature_columns, *SAMPLE_METADATA_KEYS, "images", "videos", "audios",
        ]))

    def _get_collator_with_removed_columns(self, data_collator, description=None):
        if not isinstance(data_collator, MetadataCollator):
            return super()._get_collator_with_removed_columns(data_collator, description=description)
        collator = super()._get_collator_with_removed_columns(data_collator.collator, description=description)
        return MetadataCollator(collator)

    @override
    def _get_train_sampler(self, train_dataset=None) -> Optional[torch.utils.data.Sampler]:
        if train_dataset is None:
            train_dataset = self.train_dataset
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(train_dataset)
        if train_dataset is None or not has_length(train_dataset):
            return None

        if group_by_length_requested(self.args):
            if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
                lengths = (
                    train_dataset[self.args.length_column_name]
                    if self.args.length_column_name in train_dataset.column_names
                    else None
                )
            else:
                lengths = None
            model_input_name = (
                self.processing_class.model_input_names[0] if self.processing_class is not None else None
            )
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=train_dataset,
                lengths=lengths,
                model_input_name=model_input_name,
            )

        if self._index_stream is not None:
            from accelerate.data_loader import SeedableRandomSampler

            seed = getattr(self, "_stage_seed", self.args.data_seed if self.args.data_seed is not None else self.args.seed)
            return SeedableRandomSampler(train_dataset, data_seed=seed)
        return RandomSampler(train_dataset)

    @override
    def get_train_dataloader(self, indices: Optional[List[int]] = None) -> DataLoader:
        if self.finetuning_args.update_step <= 0 and indices is None:
            return super().get_train_dataloader()

        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        if indices is not None:
            train_dataset = torch.utils.data.Subset(train_dataset, indices)

        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        if hasattr(self.weighter, "data_collator"):
            self.weighter.data_collator = data_collator

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler(train_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            if self.args.dataloader_num_workers > 0:
                dataloader_params["worker_init_fn"] = functools.partial(
                    seed_worker,
                    num_workers=self.args.dataloader_num_workers,
                    rank=self.args.process_index,
                )
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    @override
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Hand the step to the weighter once warmup is over.

        Before `warmup_step` the weighter is asked to run unweighted rather than
        being bypassed, so that a weighter which accumulates statistics still
        observes the warmup batches.
        """
        use_weighter = self.state.global_step >= self.finetuning_args.warmup_step
        return self.weighter.training_step(self, model, inputs, num_items_in_batch, use_weighter)
