# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import json
import logging
import os
import pathlib
import sys
import time
from pathlib import Path
from typing import Dict

# Import DeepSpeed first to avoid its circular import with Transformers models.
import deepspeed  # noqa: F401
import torch
import transformers
from torchvision.transforms import v2

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from qwenvl_base import replace_qwen2_vl_attention_class
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
    Qwen2VLImageProcessor,
    Trainer,
)

from internnav.dataset.internvla_n1_lerobot_dataset import make_supervised_data_module
from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
from internnav.trainer.internvla_n1_argument import (
    DataArguments,
    ModelArguments,
    TrainingArguments,
)


SYSTEM1_MODULES = (
    'traj_dit',
    'action_encoder',
    'action_decoder',
    'cond_projector',
    'memory_encoder',
    'rgb_resampler',
    'rgb_model',
    'navdp',
    'latent_queries',
)


class StepTelemetry(transformers.TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs or "loss" not in logs:
            return
        record = {
            "step": state.global_step,
            "timestamp": time.time(),
            "monotonic": time.perf_counter(),
            "loss": logs["loss"],
            "grad_norm": logs.get("grad_norm"),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        if "data_fetch_seconds" in logs:
            record["data_fetch_seconds"] = logs["data_fetch_seconds"]
        print("SOCIALGEN_STEP " + json.dumps(record), flush=True)


class BenchmarkTrainer(Trainer):
    def get_batch_samples(self, epoch_iterator, num_batches, device):
        start = time.perf_counter()
        batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        self.data_fetch_seconds = time.perf_counter() - start
        return batch

    def log(self, logs, start_time=None):
        if "loss" in logs:
            logs = {**logs, "data_fetch_seconds": self.data_fetch_seconds}
        return super().log(logs, start_time)


def load_system1_weights(model, ckpt_dir):
    """Seed System 1 from a dual-system checkpoint, leaving System 2 alone."""
    import glob

    from safetensors.torch import load_file

    shards = sorted(glob.glob(os.path.join(ckpt_dir, '*.safetensors')))
    if not shards:
        shards = sorted(glob.glob(os.path.join(ckpt_dir, 'pytorch_model*.bin')))
    if not shards:
        raise FileNotFoundError(f"no weight shards under {ckpt_dir}")

    target = model.get_model()
    own = set(target.state_dict().keys())
    picked = {}
    for shard in shards:
        blob = load_file(shard) if shard.endswith('.safetensors') else torch.load(shard, map_location='cpu')
        for k, v in blob.items():
            name = k[len('model.') :] if k.startswith('model.') else k
            if name in own and name.split('.')[0] in SYSTEM1_MODULES:
                picked[name] = v

    missing = [n for n in own if n.split('.')[0] in SYSTEM1_MODULES and n not in picked]
    if not picked:
        raise RuntimeError(f"{ckpt_dir} holds no System 1 weights; is it a dual-system checkpoint?")

    target.load_state_dict(picked, strict=False)
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"System 1 seeded from {ckpt_dir}: {len(picked)} tensors loaded")
        if missing:
            print(f"  {len(missing)} left at init, e.g. {missing[:3]}")


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        input_embeddings[-num_new_tokens:] = input_embeddings_avg


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        # model.lm_head.requires_grad = False
        for n, p in model.lm_head.named_parameters():
            p.requires_grad = False

    if 'nextdit' in model_args.system1:
        modules = [
            'action_encoder',
            'action_decoder',
            'traj_dit',
            'cond_projector',
            'memory_encoder',
            'rgb_resampler',
            'rgb_model',
        ]
        for n, p in model.model.named_parameters():
            if any(k in n for k in modules):
                p.requires_grad = True
        model.model.latent_queries.requires_grad = True
    elif 'navdp' in model_args.system1:
        for n, p in model.model.navdp.named_parameters():
            if "rgb_model" not in n:
                p.requires_grad = True
        model.model.latent_queries.requires_grad = True


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    data_args.system1 = model_args.system1
    if training_args.benchmark_only:
        if training_args.max_steps <= 0:
            raise ValueError("benchmark_only requires a positive max_steps")
        training_args.save_strategy = transformers.trainer_utils.SaveStrategy.NO
        training_args.logging_nan_inf_filter = False

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if data_args.data_augmentation:
        data_args.transform_train = v2.Compose(
            [
                v2.ToImage(),
                v2.ColorJitter(brightness=0.2, saturation=0.2),
                v2.RandomPosterize(bits=4),
                v2.RandomAdjustSharpness(sharpness_factor=1.5),
                v2.RandomAutocontrast(),
                v2.ToPILImage(),
                v2.Resize((data_args.resize_h, data_args.resize_w)),
            ]
        )
    else:
        data_args.transform_train = v2.Resize((data_args.resize_h, data_args.resize_w))

    if 'internvla-n1-system2' in model_args.model_name_or_path.lower():
        model = InternVLAN1ForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)
        data_args.image_processor = processor.image_processor
        data_args.model_type = "internvla-n1"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
        ).image_processor
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = Qwen2VLImageProcessor.from_pretrained(
            model_args.model_name_or_path,
        )
        data_args.model_type = "qwen2vl"

    if data_args.data_flatten:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if data_args.model_type == "internvla-n1":
        model.get_model().initialize_vision_modules(model_args=model_args)
        if model_args.system1_ckpt:
            load_system1_weights(model, model_args.system1_ckpt)
    set_model(model_args, model)

    if torch.distributed.get_rank() == 0:
        model.visual.print_trainable_parameters()
        model.model.print_trainable_parameters()

    if data_args.data_packing:
        data_module = make_supervised_data_module_packed(tokenizer=tokenizer, data_args=data_args)  # noqa: F821
    else:
        data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    trainer_cls = BenchmarkTrainer if training_args.benchmark_only else Trainer
    processing_class = tokenizer
    if data_args.model_type == "internvla-n1":
        # Make each dual-system checkpoint independently loadable for RGB inputs.
        processor.tokenizer = tokenizer
        processing_class = processor
    trainer = trainer_cls(model=model, processing_class=processing_class, args=training_args, **data_module)
    if training_args.step_telemetry or training_args.benchmark_only:
        trainer.add_callback(StepTelemetry())
    from tabulate import tabulate

    if trainer.is_world_process_zero():
        stat = []
        for i, (n, p) in enumerate(trainer.model.named_parameters()):
            stat.append([i, n, p.shape, p.requires_grad])
        print(tabulate(stat, headers=["idx", "name", "shape", "trainable"]))
    if not training_args.benchmark_only and list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    if training_args.benchmark_only:
        return
    if trainer.is_world_process_zero():
        data_args.image_processor.save_pretrained(training_args.output_dir)

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
