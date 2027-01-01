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

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
import sys
import copy
import math
import random
from collections import OrderedDict, deque
from datetime import datetime
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence, List

import numpy as np
import torch
import transformers

# In modern transformers, validate_quantization_for_training blocks training on
# quantized models unless wrapped in PEFT. In Video-LLaVA Stage 1, the mm_projector
# adapter is trained directly with a frozen quantized backbone.
try:
    import transformers.trainer
    import transformers.trainer_utils
    transformers.trainer.validate_quantization_for_training = lambda m: None
    transformers.trainer_utils.validate_quantization_for_training = lambda m: None
except Exception:
    pass

from videollava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, \
    DEFAULT_IM_END_TOKEN, DEFAULT_VIDEO_TOKEN, DEFAULT_VID_START_TOKEN, DEFAULT_VID_END_TOKEN, MAX_IMAGE_LENGTH, \
    MAX_VIDEO_LENGTH
from torch.utils.data import Dataset
from videollava.train.llava_trainer import LLaVATrainer, _maybe_async_upload_checkpoint_to_gdrive

from videollava import conversation as conversation_lib
from videollava.model import *
from videollava.mm_utils import tokenizer_image_token

from PIL import Image
from videollava.utils import order_pick_k

local_rank = None


def rank0_print(*args):
    if local_rank in [0, -1, None]:
        print(*args)


class FusionTrainingGuardCallback(transformers.TrainerCallback):
    """Logs 50-step avg loss/LR/gate_v2, stops on divergence (DIVERGE_GUARD), and supports STOP_AFTER_STEPS."""

    def __init__(self):
        self.loss_window = deque(maxlen=50)
        self.best_avg = None
        self.diverge_guard = os.environ.get("DIVERGE_GUARD", "1") != "0"
        self.diverge_ratio_env = os.environ.get("DIVERGE_RATIO", "").strip()
        self.stop_after_steps = int(os.environ.get("STOP_AFTER_STEPS", "0") or 0)
        self.status_file = os.environ.get("STATUS_FILE", "").strip()

    def _resolve_status_file(self, args) -> str:
        if self.status_file:
            return self.status_file
        out_dir = getattr(args, "output_dir", ".") or "."
        return os.path.join(out_dir, "train_status.txt")

    def _write_status(self, args, msg: str) -> None:
        try:
            path = self._resolve_status_file(args)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{datetime.now():%c} {msg}\n")
        except Exception:
            pass

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        loss_val = float(logs["loss"])
        if not math.isfinite(loss_val):
            if self.diverge_guard:
                msg = f"NON-FINITE loss ({loss_val}) at step {state.global_step}"
                if state.is_world_process_zero:
                    self._write_status(args, msg)
                    print(f"[DIVERGE_GUARD] {msg}. Saving checkpoint and stopping cleanly.", flush=True)
                control.should_save = True
                control.should_training_stop = True
            return

        self.loss_window.append(loss_val)
        avg_loss = sum(self.loss_window) / len(self.loss_window)
        if len(self.loss_window) == 50:
            self.best_avg = avg_loss if self.best_avg is None else min(self.best_avg, avg_loss)

        if state.is_world_process_zero and state.global_step > 0 and state.global_step % 50 == 0:
            lr = logs.get("learning_rate", float("nan"))
            best_str = f"{self.best_avg:.4f}" if self.best_avg is not None else "N/A"
            gate_str = ""
            if "gate_v2_w_norm" in logs:
                gate_str = f" gate_w={logs['gate_v2_w_norm']:.4f}"
                if "gate_v2_bias" in logs:
                    gate_str += f" gate_b={logs['gate_v2_bias']:.4f}"
            print(
                f"[STEP {state.global_step}] lr={lr:.3e} loss_50avg={avg_loss:.4f} best_50avg={best_str}{gate_str}",
                flush=True,
            )

        if self.diverge_ratio_env:
            diverge_ratio = float(self.diverge_ratio_env)
        else:
            diverge_ratio = 1.5 if getattr(args, "tune_mm_mlp_adapter", False) else 2.0

        if (
            self.diverge_guard
            and state.global_step > 100
            and len(self.loss_window) == 50
            and self.best_avg is not None
            and avg_loss > diverge_ratio * self.best_avg
        ):
            msg = f"DIVERGED at step {state.global_step} (avg {avg_loss:.4f}, best {self.best_avg:.4f}, ratio={diverge_ratio})"
            if state.is_world_process_zero:
                self._write_status(args, msg)
                print(f"[DIVERGE_GUARD] {msg}. Saving checkpoint and stopping cleanly.", flush=True)
            control.should_save = True
            control.should_training_stop = True

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop_after_steps > 0 and state.global_step >= self.stop_after_steps:
            if state.is_world_process_zero:
                print(
                    f"[STOP_AFTER_STEPS] Reached step {state.global_step} (target {self.stop_after_steps}). Saving checkpoint and stopping cleanly.",
                    flush=True,
                )
            control.should_save = True
            control.should_training_stop = True


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)   # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    freeze_mm_projector: bool = field(default=False)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_select_feature: Optional[str] = field(default="patch")

    # ===================================================================
    image_tower: Optional[str] = field(default=None)
    video_tower: Optional[str] = field(default=None)
    mha_fusion_heads: int = field(default=8)
    require_early_fusion_weights: bool = field(default=False)
    # ===================================================================

@dataclass
class DataArguments:
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_aspect_ratio: str = 'square'
    # ===================================================================
    data_path: Optional[List[str]] = field(default=None, metadata={"help": "Path to the training data."})
    image_folder: Optional[str] = field(default=None)
    video_folder: Optional[str] = field(default=None)
    num_frames: int = 8
    # ===================================================================
    # Pre-computed embedding cache (produced by scripts/precompute_embeddings.py).
    # When set, the DataLoader loads LanguageBind features from HDF5 files instead
    # of opening raw image/video files, completely bypassing the Drive FUSE IO
    # bottleneck and the frozen encoder forward pass.
    embed_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": (
            "Path to the directory containing pre-computed HDF5 embedding files "
            "(pretrain_images.h5, finetune_images.h5, etc.) and their index JSONs. "
            "Produced by scripts/precompute_embeddings.py.  When provided, the frozen "
            "LanguageBind encoder is bypassed during training."
        )},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)

    # ================================================
    tokenizer_model_max_length: Optional[int] = None
    # ================================================

def maybe_zero_3(param, ignore_status=False, name=None):
    if hasattr(param, "ds_id"):
        from deepspeed import zero
        from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True, always_include=("mm_projector", "early_fusion")):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {
            k: t for k, t in to_return.items()
            if t.requires_grad or any(kw in k for kw in always_include)
        }
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = [
        'mm_projector', 'vision_tower', 'vision_resampler',
        'early_fusion', 'image_tower', 'video_tower',
    ]
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # Only save Adapter
        keys_to_match = ['mm_projector', 'early_fusion']
        if getattr(trainer.args, "use_im_start_end", False):
            keys_to_match.extend(['embed_tokens', 'embed_in'])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
        trainer.model.config.save_pretrained(output_dir)

        current_folder = output_dir.split('/')[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith('checkpoint-'):
                mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(weight_to_save, os.path.join(mm_projector_folder, f'{current_folder}.bin'))
            else:
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx+2:cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = 'unknown'
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def preprocess_multimodal(
    sources: Sequence[str],
    data_args: DataArguments
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:

            # ======================================================================================================
            if sentence['value'].startswith(DEFAULT_IMAGE_TOKEN) or sentence['value'].startswith(DEFAULT_VIDEO_TOKEN):  # run with multi-im, multi-vid, multi-im & multi-vid
                # <video><video><image><image>\nxxxxxxxxxxxxx  # must <video> first
                # <image>\nxxxxxxxxxxxxx -> <image>\nxxxxxxxxxxxxx
                # <video>\nxxxxxxxxxxxxx -> <video>\nxxxxxxxxxxxxx

                if "mmtag" in conversation_lib.default_conversation.version:
                    sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '<Image>' + DEFAULT_IMAGE_TOKEN + '</Image>')

                IMAGE_TOKEN_NUM = sentence['value'].count(DEFAULT_IMAGE_TOKEN)
                if IMAGE_TOKEN_NUM > MAX_IMAGE_LENGTH:
                    sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN * IMAGE_TOKEN_NUM, DEFAULT_IMAGE_TOKEN * MAX_IMAGE_LENGTH).strip()
                VIDEO_TOKEN_NUM = sentence['value'].count(DEFAULT_VIDEO_TOKEN)
                if VIDEO_TOKEN_NUM > MAX_VIDEO_LENGTH:
                    sentence['value'] = sentence['value'].replace(DEFAULT_VIDEO_TOKEN * VIDEO_TOKEN_NUM, DEFAULT_VIDEO_TOKEN * MAX_VIDEO_LENGTH).strip()

            # a <video> is treated as `num_frames * <image>`
            replace_token, vid_replace_token = DEFAULT_IMAGE_TOKEN, DEFAULT_IMAGE_TOKEN * data_args.num_frames
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
                vid_replace_token = DEFAULT_VID_START_TOKEN + vid_replace_token + DEFAULT_VID_END_TOKEN

            # <video><video><image><image>\nxxxxxxxxxxxxx -> `num_frames*<image>``num_frames*<image>`<image><image>\nxxxxxxxxxxxxx
            # <video>\nxxxxxxxxxxxxx -> `num_frames*<image>`\nxxxxxxxxxxxxx
            # print('before replace_token:', [sentence['value']])
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)
            sentence['value'] = sentence['value'].replace(DEFAULT_VIDEO_TOKEN, vid_replace_token)
            # print('after replace_token:', [sentence['value']])
            # ======================================================================================================

    return sources


def preprocess_llama_2(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_2

    # Mask targets
    sep = "[/INST] "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_v1(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    # Detect whether standalone tokenization of subsequent rounds adds a spurious
    # leading token (e.g. SentencePiece space 29871 in transformers >= 4.34 / v5).
    _probe_a = tokenizer("A" + conv.sep2).input_ids
    _probe_b = tokenizer(conv.roles[0] + ":").input_ids
    _probe_ab = tokenizer("A" + conv.sep2 + conv.roles[0] + ":").input_ids
    _round_delta = max(0, (len(_probe_b) - 1) - (len(_probe_ab) - len(_probe_a)))
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            if i != 0 and _round_delta:
                round_len -= _round_delta
                instruction_len -= _round_delta

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_mpt(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations
    input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.MPT

    # Mask targets
    sep = conv.sep + conv.roles[1]
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])] # system + user + gpt
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx+2]))    # user + gpt
        cur_len = 0
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep
            round_len = len(tokenizer_image_token(rou, tokenizer)) + len(tokenizer_image_token(conv.sep, tokenizer))
            instruction_len = len(tokenizer_image_token(parts[0], tokenizer))
            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_plain(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        assert len(source) == 2
        assert DEFAULT_IMAGE_TOKEN in source[0]['value']
        source[0]['value'] = DEFAULT_IMAGE_TOKEN
        conversation = source[0]['value'] + source[1]['value'] + conversation_lib.default_conversation.sep
        conversations.append(conversation)
    # tokenize conversations
    input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        tokenized_len = len(tokenizer_image_token(source[0]['value'], tokenizer))
        target[:tokenized_len] = IGNORE_INDEX

    return dict(input_ids=input_ids, labels=targets)


def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.PLAIN:
        return preprocess_plain(sources, tokenizer)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.LLAMA_2:
        return preprocess_llama_2(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version.startswith("v1"):
        return preprocess_v1(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version == "mpt":
        return preprocess_mpt(sources, tokenizer)
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)
    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_image_token(prompt, tokenizer)) for prompt in prompts]

    if has_image:
        input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_image:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source], tokenizer)["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)

def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result

class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str,
                 tokenizer: transformers.PreTrainedTokenizer,
                 data_args: DataArguments):
        super(LazySupervisedDataset, self).__init__()
        # ================================================
        list_data_dict = []
        video_skipped = 0
        for data in data_path:
            with open(data, "r") as f:
                cur_data = json.load(f)
            for i in cur_data:
                # Image-only pipeline: filter out any video samples
                if 'video' in i:
                    video_skipped += 1
                    continue
                if 'id' in i and '_orig_id' not in i:
                    i['_orig_id'] = str(i['id'])
                i['id'] = len(list_data_dict)
                list_data_dict.append(i)
        if video_skipped > 0:
            rank0_print(f"[Dataset] Image-only mode active: filtered out {video_skipped:,} video samples. Retained {len(list_data_dict):,} image/text samples.")
        # ================================================

        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args

        # ── Pre-computed embedding cache (optional) ───────────────────────
        # Populated when data_args.embed_cache_dir is set.  Stores an LRU-bounded
        # pool of open h5py file handles per worker PID to prevent hitting ulimit -n
        # and to stay fork-safe across DataLoader worker processes.
        self._h5_handles: OrderedDict = OrderedDict()  # path -> h5py.File (per worker)
        self._h5_max_open: int = 32
        self._h5_pid: int = os.getpid()
        self._embed_image_index: dict = {}   # rel_path -> row_int or {"shard": ..., "idx": ...}
        self._embed_video_index: dict = {}   # rel_path -> row_int or {"shard": ..., "idx": ...}
        self._embed_text_index: dict = {}    # sample_id/media_path -> {"offset": int, "length": int, ...}
        self._embed_image_h5_name: Optional[str] = None
        self._embed_video_h5_name: Optional[str] = None
        self._embed_text_h5_name: Optional[str] = None
        self._embed_image_feature_dim: Optional[int] = None

        if data_args.embed_cache_dir:
            self._init_embed_cache(data_args.embed_cache_dir)

    # ── Embedding-cache helpers ───────────────────────────────────────────

    def _get_h5(self, h5_path: str):
        """Returns a fork-safe, LRU-cached read-only h5py.File handle."""
        import h5py
        cur_pid = os.getpid()
        if cur_pid != self._h5_pid:
            # Forked worker: discard inherited parent handles cleanly
            self._h5_handles = OrderedDict()
            self._h5_pid = cur_pid
        if h5_path in self._h5_handles:
            self._h5_handles.move_to_end(h5_path)
            return self._h5_handles[h5_path]
        while len(self._h5_handles) >= self._h5_max_open:
            _, old_f = self._h5_handles.popitem(last=False)
            try:
                old_f.close()
            except Exception:
                pass
        try:
            f = h5py.File(h5_path, "r", swmr=True)
        except Exception:
            f = h5py.File(h5_path, "r")
        self._h5_handles[h5_path] = f
        return f

    def _init_embed_cache(self, cache_dir: str):
        """Loads index JSONs matching the active dataset split and verifies key overlap."""
        cdir = pathlib.Path(cache_dir)
        if not cdir.exists():
            rank0_print(f"[EmbedCache] WARNING: cache_dir does not exist: {cdir}")
            return

        # Pick preferred split order based on data_path names
        data_paths_str = " ".join(str(p).lower() for p in (self.data_args.data_path or []))
        if "tune" in data_paths_str:
            prefixes = ["finetune", "pretrain"]
        else:
            prefixes = ["pretrain", "finetune"]

        # Sample a handful of image paths & IDs from current dataset to verify overlap
        probe_imgs = []
        probe_ids = []
        for s in self.list_data_dict[:200]:
            if "image" in s:
                img = s["image"][0] if isinstance(s["image"], list) else s["image"]
                probe_imgs.append(img)
            if "_orig_id" in s:
                probe_ids.append(str(s["_orig_id"]))
            if len(probe_imgs) >= 32 and len(probe_ids) >= 32:
                break

        for prefix in prefixes:
            img_idx_path = cdir / f"{prefix}_image_index.json"
            vid_idx_path = cdir / f"{prefix}_video_index.json"
            txt_idx_path = cdir / f"{prefix}_text_index.json"
            img_h5_path  = cdir / f"{prefix}_images.h5"
            vid_h5_path  = cdir / f"{prefix}_videos.h5"
            txt_h5_path  = cdir / f"{prefix}_text.h5"

            if img_idx_path.exists() and self._embed_image_h5_name is None:
                has_img_h5 = img_h5_path.exists() or any(cdir.glob(f"{prefix}_images_shard_*.h5"))
                if has_img_h5:
                    idx = json.loads(img_idx_path.read_text())
                    overlap = sum(1 for p in probe_imgs if p in idx) if probe_imgs else 1
                    if idx and overlap > 0:
                        self._embed_image_index   = idx
                        self._embed_image_h5_name = str(img_h5_path)
                        feat_dim: Optional[int] = None
                        meta_path = cdir / f"{prefix}_meta.json"
                        if meta_path.exists():
                            try:
                                meta_obj = json.loads(meta_path.read_text())
                                if "visual_dim" in meta_obj:
                                    feat_dim = int(meta_obj["visual_dim"])
                            except Exception:
                                feat_dim = None
                        if feat_dim is None:
                            try:
                                first_key = next(iter(idx))
                                first_entry = idx[first_key]
                                if isinstance(first_entry, dict):
                                    shard_name = first_entry.get("shard", "")
                                    probe_h5 = str(cdir / shard_name)
                                else:
                                    probe_h5 = str(img_h5_path)
                                h5 = self._get_h5(probe_h5)
                                feat_dim = int(h5["features"].shape[-1])
                            except Exception:
                                feat_dim = None
                        self._embed_image_feature_dim = feat_dim
                        rank0_print(
                            f"[EmbedCache] Image cache active: {img_idx_path.name} "
                            f"({len(idx):,} entries, probe overlap {overlap}/{len(probe_imgs)}, dim={self._embed_image_feature_dim})"
                        )

            if vid_idx_path.exists() and self._embed_video_h5_name is None:
                has_vid_h5 = vid_h5_path.exists() or any(cdir.glob(f"{prefix}_videos_shard_*.h5"))
                if has_vid_h5:
                    idx = json.loads(vid_idx_path.read_text())
                    if idx:
                        self._embed_video_index   = idx
                        self._embed_video_h5_name = str(vid_h5_path)
                        rank0_print(
                            f"[EmbedCache] Video cache active: {vid_idx_path.name} "
                            f"({len(idx):,} entries)"
                        )

            if txt_idx_path.exists() and txt_h5_path.exists() and self._embed_text_h5_name is None:
                idx = json.loads(txt_idx_path.read_text())
                overlap_id = sum(1 for k in probe_ids if k in idx) if probe_ids else 0
                overlap_img = sum(1 for p in probe_imgs if p in idx) if probe_imgs else 0
                if idx and (overlap_id > 0 or overlap_img > 0 or (not probe_ids and not probe_imgs)):
                    self._embed_text_index   = idx
                    self._embed_text_h5_name = str(txt_h5_path)
                    rank0_print(
                        f"[EmbedCache] Text cache active: {txt_h5_path.name} "
                        f"({len(idx):,} keys, probe id/img overlap {overlap_id}/{overlap_img})"
                    )

    def _load_image_feature(self, rel_path: str) -> Optional[torch.Tensor]:
        """Returns pre-computed image feature tensor [N_patches, D] (fp16) or None."""
        if not self._embed_image_h5_name:
            return None
        entry = self._embed_image_index.get(rel_path)
        if entry is None and "/" in rel_path:
            # Fallback: try stripping leading folder prefix (e.g. llava_image/...)
            alt = rel_path.split("/", 1)[1]
            entry = self._embed_image_index.get(alt)
        if entry is None:
            return None
        try:
            if isinstance(entry, dict):
                shard_name = entry.get("shard", "")
                h5_path = str(pathlib.Path(self._embed_image_h5_name).parent / shard_name)
                row = entry.get("idx", 0)
            else:
                h5_path = self._embed_image_h5_name
                row = entry

            h5 = self._get_h5(h5_path)
            feat_np = np.array(h5["features"][row], copy=True)  # [N, D] np.float16
            return torch.from_numpy(feat_np)                    # [N, D] torch.float16
        except Exception as exc:
            rank0_print(f"[EmbedCache] Failed to load image feature for {rel_path}: {exc}")
            return None

    def _load_video_feature(self, rel_path: str) -> Optional[torch.Tensor]:
        """Returns pre-computed video feature tensor [T, N_patches, D] (fp16) or None."""
        if not self._embed_video_h5_name or rel_path not in self._embed_video_index:
            return None
        try:
            entry = self._embed_video_index[rel_path]
            if isinstance(entry, dict):
                shard_name = entry.get("shard", "")
                h5_path = str(pathlib.Path(self._embed_video_h5_name).parent / shard_name)
                row = entry.get("idx", 0)
            else:
                h5_path = self._embed_video_h5_name
                row = entry

            h5 = self._get_h5(h5_path)
            feat_np = np.array(h5["features"][row], copy=True)  # [T, N, D] np.float16
            return torch.from_numpy(feat_np)                    # [T, N, D] torch.float16
        except Exception as exc:
            rank0_print(f"[EmbedCache] Failed to load video feature for {rel_path}: {exc}")
            return None

    def _load_text_feature(self, i: int) -> Optional[Dict[str, torch.Tensor]]:
        """
        Returns pre-tokenized input_ids and labels for sample index i.
        Matches by image path or original JSON id and verifies media_path equality
        so subset/reordered ablation datasets can never load a mismatched caption.
        """
        if not self._embed_text_h5_name or not self._embed_text_index:
            return None
        sample = self.list_data_dict[i]
        expected_media = sample.get("image") if "image" in sample else sample.get("video")

        meta = None
        # 0. Collision-free composite key (handles duplicate image paths in Stage 2 finetune JSONs)
        if "_orig_id" in sample:
            comp_key = f"id:{sample['_orig_id']}|media:{expected_media or ''}"
            if comp_key in self._embed_text_index:
                meta = self._embed_text_index[comp_key]
        # 1. Preferred key: unique media path (immune to subset/reindexing)
        if meta is None and isinstance(expected_media, str) and expected_media in self._embed_text_index:
            meta = self._embed_text_index[expected_media]
        # 2. Original JSON sample id
        if meta is None and "_orig_id" in sample:
            cand = self._embed_text_index.get(str(sample["_orig_id"]))
            if cand is not None and (expected_media is None or cand.get("media_path") == expected_media):
                meta = cand
        # 3. Sequential index fallback ONLY if media_path matches
        if meta is None:
            cand = self._embed_text_index.get(str(i))
            if cand is not None and (expected_media is None or cand.get("media_path") == expected_media):
                meta = cand
        if meta is None:
            return None
        try:
            h5 = self._get_h5(self._embed_text_h5_name)
            start = meta["offset"]
            length = meta["length"]
            end = start + length
            input_ids = torch.from_numpy(np.array(h5["token_ids"][start:end], dtype=np.int64))
            labels = torch.from_numpy(np.array(h5["labels"][start:end], dtype=np.int64))
            return {"input_ids": input_ids.unsqueeze(0), "labels": labels.unsqueeze(0)}
        except Exception as exc:
            rank0_print(f"[EmbedCache] Failed to load text feature for sample {i}: {exc}")
            return None

    def __len__(self):
        return len(self.list_data_dict)

    # @property
    # def lengths(self):
    #     length_list = []
    #     for sample in self.list_data_dict:
    #         img_tokens = 128 if 'image' in sample else 0
    #         length_list.append(sum(len(conv['value'].split()) for conv in sample['conversations']) + img_tokens)
    #     return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv['value'].split()) for conv in sample['conversations'])
            # ===========================================================================
            cur_len = cur_len if ('image' in sample or 'video' in sample) else -cur_len
            # ===========================================================================
            length_list.append(cur_len)
        return length_list
    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        try:
            sources = self.list_data_dict[i]
            if isinstance(i, int):
                sources = [sources]
            assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
            # ======================================================================================================
            if 'image' in sources[0] and 'video' not in sources[0]:
                # rank0_print('image')
                image_file = self.list_data_dict[i]['image']
                image_folder = self.data_args.image_folder
                image_processor = self.data_args.image_processor
                image_file = image_file if isinstance(image_file, list) else [image_file]
                image_file = order_pick_k(image_file, MAX_IMAGE_LENGTH)

                # -- Try pre-computed embedding cache first -----------------
                image = [self._load_image_feature(f) for f in image_file]
                if any(feat is None for feat in image):
                    # Fall back to raw pixel loading for missing cache entries
                    image = [Image.open(os.path.join(image_folder, file)).convert('RGB')
                             for file in image_file]
                    if self.data_args.image_aspect_ratio == 'pad':
                        image = [expand2square(i, tuple(int(x * 255) for x in image_processor.image_mean))
                                 for i in image]
                    image = [image_processor.preprocess(i, return_tensors='pt')['pixel_values'][0]
                             for i in image]
                # ----------------------------------------------------------

                cached_text = self._load_text_feature(i)
                if cached_text is not None:
                    data_dict = cached_text
                else:
                    sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
                    data_dict = preprocess(sources, self.tokenizer, has_image=True)

            elif 'image' not in sources[0] and 'video' in sources[0]:
                # rank0_print('video')
                video_file = self.list_data_dict[i]['video']
                video_folder = self.data_args.video_folder
                video_processor = self.data_args.video_processor
                video_file = video_file if isinstance(video_file, list) else [video_file]
                video_file = order_pick_k(video_file, MAX_VIDEO_LENGTH)

                # -- Try pre-computed embedding cache first -----------------
                image = [self._load_video_feature(f) for f in video_file]
                if any(feat is None for feat in image):
                    video = [os.path.join(video_folder, file) for file in video_file]
                    image = [video_processor(i, return_tensors='pt')['pixel_values'][0] for i in video]
                # ----------------------------------------------------------

                cached_text = self._load_text_feature(i)
                if cached_text is not None:
                    data_dict = cached_text
                else:
                    sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
                    data_dict = preprocess(sources, self.tokenizer, has_image=True)

            elif 'image' in sources[0] and 'video' in sources[0]:
                # rank0_print('image & video')
                # video must before image
                video_file = self.list_data_dict[i]['video']
                video_folder = self.data_args.video_folder
                video_processor = self.data_args.video_processor

                image_file = self.list_data_dict[i]['image']
                image_folder = self.data_args.image_folder
                image_processor = self.data_args.image_processor

                image_file = image_file if isinstance(image_file, list) else [image_file]
                image_file = order_pick_k(image_file, MAX_IMAGE_LENGTH)
                image = [Image.open(os.path.join(image_folder, file)).convert('RGB') for file in image_file]
                if self.data_args.image_aspect_ratio == 'pad':
                    image = [expand2square(i, tuple(int(x * 255) for x in image_processor.image_mean)) for i in image]
                    image = [image_processor.preprocess(i, return_tensors='pt')['pixel_values'][0] for i in image]
                else:
                    image = [image_processor.preprocess(i, return_tensors='pt')['pixel_values'][0] for i in image]

                video_file = video_file if isinstance(video_file, list) else [video_file]
                video_file = order_pick_k(video_file, MAX_VIDEO_LENGTH)
                video = [os.path.join(video_folder, file) for file in video_file]
                video = [video_processor(i, return_tensors='pt')['pixel_values'][0] for i in video]  # fake image

                image = video + image  # video must before image

                cached_text = self._load_text_feature(i)
                if cached_text is not None:
                    data_dict = cached_text
                else:
                    sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
                    data_dict = preprocess(sources, self.tokenizer, has_image=True)
            else:
                cached_text = self._load_text_feature(i)
                if cached_text is not None:
                    data_dict = cached_text
                else:
                    sources = copy.deepcopy([e["conversations"] for e in sources])
                    data_dict = preprocess(sources, self.tokenizer, has_image=False)

            # ==========================================================================================================

            if isinstance(i, int):
                data_dict["input_ids"] = data_dict["input_ids"][0]
                data_dict["labels"] = data_dict["labels"][0]
                if "text_embeddings" in data_dict:
                    data_dict["text_embeddings"] = data_dict["text_embeddings"][0]
            # image exist in the data
            if 'image' in self.list_data_dict[i] or 'video' in self.list_data_dict[i]:
                data_dict['image'] = image
            elif self.data_args.is_multimodal:
                # image does not exist in the data, but the model is multimodal
                if self._embed_image_h5_name:
                    dummy_dim = self._embed_image_feature_dim or 1024
                    data_dict['image'] = [torch.zeros(1, dummy_dim, dtype=torch.float16)]
                else:
                    crop_size = {'height': 224, 'width': 224}  # dummy image
                    data_dict['image'] = [torch.zeros(3, crop_size['height'], crop_size['width'])]
            return data_dict
        except Exception as e:
            print(f'Error with {e}')
            return self.__getitem__(random.randint(0, self.__len__() - 1))


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                 batch_first=True,
                                                 padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, :self.tokenizer.model_max_length]
        labels = labels[:, :self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        # ======================================================================================================
        # origin image, if batch_size=6: [[image], [image], [video], [image, image], [video, video], [video, image]]
        '''
            will be converted to a sequence of list, if batch size=6:
            [
                image(3, 224, 224),      # sample 1
                image(3, 224, 224),      # sample 2
                video(8, 3, 224, 224),   # sample 3
                image(3, 224, 224),      # sample 4
                image(3, 224, 224),      # sample 4
                video(8, 3, 224, 224),   # sample 5
                video(8, 3, 224, 224),   # sample 5
                video(8, 3, 224, 224),   # sample 6
                image(3, 224, 224),      # sample 6
            ]
        '''
        if 'image' in instances[0]:
            images = [instance['image'] for instance in instances]

            # adapt to multi-video or multi-image or multi-image & video
            new_images = []
            for image in images:
                if type(image) is list:
                    for i in image:
                        new_images.append(i)
                else:
                    new_images.append(image)
            images = new_images

        # ==========Too many videos or images may lead to OOM, so we encode them one by one======================
            batch['images'] = images
        #     if all(x is not None and x.shape == images[0].shape for x in images):  # if all images or all videos
        #         batch['images'] = torch.stack(images)
        #     else:
        #         batch['images'] = images
        else:
            raise ValueError(f'pretrain, {instances}')
        if "images" in batch:
            batch["images"] = [image.to(dtype=torch.bfloat16) if image.dtype == torch.float32 else image for image in batch["images"]]
        if "videos" in batch:
            batch["videos"] = [video.to(dtype=torch.bfloat16) if video.dtype == torch.float32 else video for video in batch["videos"]]
        return batch


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer,
                                data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedDataset(tokenizer=tokenizer,
                                data_path=data_args.data_path,
                                data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def train():
    global local_rank

    for i, arg in enumerate(sys.argv):
        if arg == "--evaluation_strategy":
            sys.argv[i] = "--eval_strategy"

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, _ = parser.parse_args_into_dataclasses(return_remaining_strings=True)
    local_rank = training_args.local_rank

    # Ensure PyTorch distributed is initialized so DeepSpeed bypasses mpi4py discovery
    if not torch.distributed.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        try:
            torch.distributed.init_process_group(
                backend=backend,
                init_method="env://",
                rank=int(os.environ["RANK"]),
                world_size=int(os.environ["WORLD_SIZE"])
            )
        except Exception as e:
            rank0_print(f"Warning: Could not initialize torch.distributed process group: {e}")

    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig
        bnb_model_from_pretrained_args.update(dict(
            device_map={"": training_args.device},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                llm_int8_skip_modules=["mm_projector", "early_fusion_attn", "early_fusion_ln", "early_fusion_kv_ln", "early_fusion_gate_linear"],
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type # {'fp4', 'nf4'}
            )
        ))
    # ==========================================================================
    if model_args.image_tower is not None or model_args.video_tower is not None:
    # ==========================================================================
        if 'mpt' in model_args.model_name_or_path:
            config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
            config.attn_config['attn_impl'] = training_args.mpt_attn_impl
            model = LlavaMPTForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                config=config,
                cache_dir=training_args.cache_dir,
                **bnb_model_from_pretrained_args
            )
        else:
            model = LlavaLlamaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                torch_dtype=compute_dtype,
                **bnb_model_from_pretrained_args
            )
    else:
        model = transformers.LlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            torch_dtype=compute_dtype,
            **bnb_model_from_pretrained_args
        )
    model.config.use_cache = False
    # publish the compute dtype so the multimodal assembler / fusion pick the
    # same dtype as the LLM (they default to fp16 when this is unset).
    model.config.bf16 = training_args.bf16
    model.config.fp16 = training_args.fp16

    if model_args.freeze_backbone:
        model.model.requires_grad_(False)

    if training_args.bits in [4, 8]:
        from peft import prepare_model_for_kbit_training
        model.config.torch_dtype = (torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else torch.float32))
        model.config.fp16 = training_args.fp16
        model.config.bf16 = training_args.bf16
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing)
        if training_args.fp16:
            if hasattr(model.get_model(), 'embed_tokens'):
                model.get_model().embed_tokens.to(torch.float16)
        elif training_args.bf16:
            if hasattr(model.get_model(), 'embed_tokens'):
                model.get_model().embed_tokens.to(torch.bfloat16)

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_all_linear_names(model),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA adapters...")
        model = get_peft_model(model, lora_config)

    if 'mpt' in model_args.model_name_or_path:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right"
        )
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if model_args.version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )
    elif model_args.version == "v0.5":
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    # =============================================================================================================
    if model_args.image_tower is not None or model_args.video_tower is not None:
        model.config.mha_fusion_heads = model_args.mha_fusion_heads
        model.config.use_embed_cache = bool(data_args.embed_cache_dir and os.path.isdir(data_args.embed_cache_dir))
        # print(model_args)
        model.get_model().initialize_vision_modules(
            model_args=model_args,
            fsdp=training_args.fsdp
        )
        # initialize_vision_modules creates mm_projector / early_fusion_* lazily
        # with the default fp32 dtype.  The LLM runs in bf16 here, so cast them
        # to the same compute dtype; otherwise the concatenated visual tokens
        # stay fp32 and the first Llama q_proj dies with "float != bfloat16".
        for _name in ("mm_projector", "early_fusion_attn", "early_fusion_ln",
                      "early_fusion_kv_ln", "early_fusion_gate_linear"):
            _mod = getattr(model.get_model(), _name, None)
            if _mod is not None:
                _mod.to(dtype=compute_dtype)
        # from_pretrained() runs _init_weights() on MISSING early_fusion_* keys,
        # overwriting the zero-init of early_fusion_gate_linear with N(0, 0.02)
        # (norm ~1.83), which injects random noise at step 0 (loss ~8.3 vs ~1.0).
        # Re-zero the gate when starting fresh (no pretrain_mm_mlp_adapter loaded).
        if model_args.pretrain_mm_mlp_adapter is None:
            _gate = getattr(model.get_model(), "early_fusion_gate_linear", None)
            if _gate is not None:
                torch.nn.init.zeros_(_gate.weight)
                if _gate.bias is not None:
                    torch.nn.init.zeros_(_gate.bias)
                rank0_print("[INFO] Re-zeroed early_fusion_gate_linear for fresh init.")
        if model_args.image_tower is not None:
            image_tower = model.get_image_tower()
            image_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)
            # Ensure position_ids buffer is valid and on the training device (fixes HF transformers v4.45+ uninitialized buffer bug)
            sub_tower = getattr(image_tower, 'image_tower', image_tower)
            emb = getattr(sub_tower, 'embeddings', None)
            if emb is not None and hasattr(emb, 'position_embedding'):
                num_pos = emb.position_embedding.weight.shape[0]
                emb.position_ids = torch.arange(num_pos, device=training_args.device).unsqueeze(0)

            data_args.image_processor = image_tower.image_processor
            data_args.is_multimodal = True
        if model_args.video_tower is not None:
            video_tower = model.get_video_tower()
            video_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)
            # Ensure position_ids buffer is valid and on the training device
            sub_tower = getattr(video_tower, 'video_tower', video_tower)
            emb = getattr(sub_tower, 'embeddings', None)
            if emb is not None and hasattr(emb, 'position_embedding'):
                num_pos = emb.position_embedding.weight.shape[0]
                emb.position_ids = torch.arange(num_pos, device=training_args.device).unsqueeze(0)

            data_args.video_processor = video_tower.video_processor
            data_args.is_multimodal = True
            data_args.num_frames = video_tower.config.num_frames

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # =============================================================================================================


        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.tokenizer_padding_side = tokenizer.padding_side

        # =============================================================================================================
        tokenizer_model_max_length = training_args.tokenizer_model_max_length
        model.config.tokenizer_model_max_length = tokenizer.model_max_length if tokenizer_model_max_length is None else tokenizer_model_max_length
        # =============================================================================================================
        
        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        training_args.freeze_mm_projector = model_args.freeze_mm_projector
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            if not model_args.freeze_mm_projector:
                for p in model.get_model().mm_projector.parameters():
                    p.requires_grad = True
            for name, param in model.get_model().named_parameters():
                if 'early_fusion' in name:
                    param.requires_grad = True
        elif model_args.freeze_mm_projector:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False
            for name, param in model.get_model().named_parameters():
                if 'early_fusion' in name:
                    param.requires_grad = False

        trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        trainable_names = [n for n, _ in trainable_params]
        trainable_count = sum(p.numel() for _, p in trainable_params)
        lora_elems = sum(p.numel() for n, p in trainable_params if "lora_" in n)
        proj_elems = sum(p.numel() for n, p in trainable_params if "mm_projector" in n)
        ef_elems = sum(p.numel() for n, p in trainable_params if "early_fusion" in n)
        rank0_print(f"[INFO] Learning rate: {training_args.learning_rate} (mm_projector_lr={training_args.mm_projector_lr})")
        rank0_print(
            f"[INFO] Trainable parameter count: {trainable_count:,} ({len(trainable_names)} tensors) "
            f"[lora={lora_elems:,}, mm_projector={proj_elems:,}, early_fusion={ef_elems:,}]"
        )
        non_lora_trainable = [n for n in trainable_names if "lora_" not in n]
        lora_trainable = [n for n in trainable_names if "lora_" in n]
        for _tn in non_lora_trainable:
            rank0_print(f"  trainable (non-lora): {_tn}")
        if len(lora_trainable) <= 20:
            for _tn in lora_trainable:
                rank0_print(f"  trainable (lora): {_tn}")
        else:
            for _tn in lora_trainable[:4]:
                rank0_print(f"  trainable (lora): {_tn}")
            rank0_print(f"  ... ({len(lora_trainable) - 4} more LoRA tensors)")

        if training_args.bits in [4, 8]:
            # In native PyTorch FP16 AMP training, trainable parameters must have float32 master weights
            # so that their gradients are float32, allowing PyTorch's GradScaler to unscale them without error.
            # When bf16 is used, compute_dtype (bfloat16) can be used directly as GradScaler is not involved.
            adapter_dtype = torch.bfloat16 if training_args.bf16 else torch.float32
            model.get_model().mm_projector.to(dtype=adapter_dtype, device=training_args.device)
            for name, module in model.get_model().named_children():
                if 'early_fusion' in name:
                    module.to(dtype=adapter_dtype, device=training_args.device)

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_projector_lr = training_args.mm_projector_lr
        training_args.use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer
        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
                elif training_args.fp16:
                    module = module.to(torch.float16)
            if 'norm' in name:
                # Keep RMSNorm in compute_dtype (fp16/bf16) to avoid upcasting hidden_states to float32.
                # If norm is float32, hidden_states becomes float32, which disables memory-efficient SDPA
                # attention on Turing/Ampere GPUs and forces bitsandbytes 8-bit linear to allocate duplicate
                # float32<->float16 cast buffers on every projection, causing massive CUDA OOM.
                if model_args.tune_mm_mlp_adapter or not any(p.requires_grad for p in module.parameters()):
                    module = module.to(compute_dtype)
                else:
                    module = module.to(torch.float32)
            if 'lm_head' in name or 'embed_tokens' in name:
                if hasattr(module, 'weight'):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)
                    elif training_args.fp16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.float16)

        # Ensure all FROZEN non-quantized float32 parameters (e.g. upcast by prepare_model_for_kbit_training)
        # in the LLM backbone are in compute_dtype (fp16/bf16) so hidden states stay strictly in compute_dtype.
        # Trainable parameters (requires_grad=True) must remain float32 for PyTorch AMP GradScaler compatibility.
        for param in model.parameters():
            if not param.requires_grad and param.dtype == torch.float32 and param.__class__.__name__ not in ["Params4bit", "Int8Params"]:
                param.data = param.data.to(compute_dtype)

    # DeepSpeed does not support 4-bit / 8-bit quantized models (.to() calls crash bitsandbytes).
    if training_args.bits in [4, 8] and getattr(training_args, "deepspeed", None):
        rank0_print("[INFO] Backbone is quantized (8-bit/4-bit). DeepSpeed does not support quantized layers (.to() incompatibility). Disabling DeepSpeed in favor of PyTorch native training.")
        training_args.deepspeed = None
        if hasattr(training_args, "hf_deepspeed_config"):
            training_args.hf_deepspeed_config = None

    data_module = make_supervised_data_module(tokenizer=tokenizer,
                                              data_args=data_args)
    if data_args.embed_cache_dir and hasattr(model.get_model(), "mm_projector"):
        train_ds = data_module["train_dataset"]
        feat_dim = getattr(train_ds, "_embed_image_feature_dim", None)
        proj_trainable = any(p.requires_grad for p in model.get_model().mm_projector.parameters())
        if proj_trainable and feat_dim is not None and feat_dim == getattr(model.config, "hidden_size", 4096):
            raise ValueError(
                f"Cached image embeddings in '{data_args.embed_cache_dir}' have dim={feat_dim} "
                f"(already projected to LLM hidden_size), which bypasses mm_projector in encode_images() "
                f"and yields zero gradients while mm_projector is trainable. Either precompute pre-projector "
                f"[256, 1024] features (without --project_visual) or pass --freeze_mm_projector True."
            )
    # Mark nn.MultiheadAttention (early_fusion_attn) as a DeepSpeed ZeRO-3 leaf module
    # so out_proj.weight/bias are gathered and released atomically with in_proj_weight/bias.
    # Without this, PyTorch's F.multi_head_attention_forward accesses out_proj.* directly
    # without calling out_proj.forward(), which can desync ZeRO-3's parameter fetch queue
    # (especially right after a checkpoint save).
    if getattr(training_args, "deepspeed", None):
        try:
            from deepspeed.utils import set_z3_leaf_modules
            set_z3_leaf_modules(model, [torch.nn.MultiheadAttention])
            rank0_print("[INFO] Marked nn.MultiheadAttention as DeepSpeed ZeRO-3 leaf module.")
        except Exception:
            for _m in model.modules():
                if isinstance(_m, torch.nn.MultiheadAttention):
                    _m._z3_leaf = True
            rank0_print("[INFO] Set _z3_leaf=True on nn.MultiheadAttention modules.")

    trainer = LLaVATrainer(model=model,
                    tokenizer=tokenizer,
                    args=training_args,
                    callbacks=[FusionTrainingGuardCallback()],
                    **data_module)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ckpts = [p for p in pathlib.Path(training_args.output_dir).glob("checkpoint-*") if p.is_dir()]
    valid_resume_ckpts = [c for c in ckpts if (c / "trainer_state.json").exists()]

    # Helper: load adapter weights from a checkpoint's mm_projector.bin into the model
    def _load_adapter_from_ckpt(ckpt_path):
        adapter_path = ckpt_path / "mm_projector.bin"
        if not adapter_path.exists():
            return
        rank0_print(f"[INFO] Loading adapter weights from {adapter_path} ...")
        adapter_weights = torch.load(str(adapter_path), map_location="cpu")
        proj_weights = {k.split("mm_projector.")[1]: v for k, v in adapter_weights.items() if "mm_projector." in k}
        if proj_weights:
            model.get_model().mm_projector.load_state_dict(proj_weights, strict=False)
        early_attn = {k.split("early_fusion_attn.")[1]: v for k, v in adapter_weights.items() if "early_fusion_attn." in k}
        if early_attn and hasattr(model.get_model(), "early_fusion_attn") and model.get_model().early_fusion_attn is not None:
            model.get_model().early_fusion_attn.load_state_dict(early_attn, strict=False)
        early_ln = {k.split("early_fusion_ln.")[1]: v for k, v in adapter_weights.items() if "early_fusion_ln." in k}
        if early_ln and hasattr(model.get_model(), "early_fusion_ln") and model.get_model().early_fusion_ln is not None:
            model.get_model().early_fusion_ln.load_state_dict(early_ln, strict=False)
        early_kv_ln = {k.split("early_fusion_kv_ln.")[1]: v for k, v in adapter_weights.items() if "early_fusion_kv_ln." in k}
        if early_kv_ln and hasattr(model.get_model(), "early_fusion_kv_ln") and model.get_model().early_fusion_kv_ln is not None:
            model.get_model().early_fusion_kv_ln.load_state_dict(early_kv_ln, strict=False)
        gate_lin_keys = {k.split('early_fusion_gate_linear.')[1]: v
                         for k, v in adapter_weights.items()
                         if 'early_fusion_gate_linear.' in k}
        if gate_lin_keys and hasattr(model.get_model(), 'early_fusion_gate_linear') and model.get_model().early_fusion_gate_linear is not None:
            model.get_model().early_fusion_gate_linear.load_state_dict(gate_lin_keys, strict=False)
        rank0_print("[SUCCESS] Adapter weights loaded.")

    if valid_resume_ckpts and getattr(training_args, 'tune_mm_mlp_adapter', False):
        latest_ckpt = max(valid_resume_ckpts,
                          key=lambda p: int(p.name.split("-")[1]) if len(p.name.split("-")) > 1 and p.name.split("-")[1].isdigit() else 0)
        has_ds_shards = any(latest_ckpt.glob("global_step*"))
        if has_ds_shards:
            rank0_print(f"[INFO] Resuming full DeepSpeed checkpoint from {latest_ckpt}")
            trainer.train(resume_from_checkpoint=str(latest_ckpt))
        else:
            rank0_print(f"[INFO] Adapter-only resume from {latest_ckpt} (restoring fusion weights, optimizer & scheduler)")
            _load_adapter_from_ckpt(latest_ckpt)
            import transformers.trainer as _trainer_mod
            import transformers.integrations.deepspeed as _ds_mod
            _orig_ds_load1 = getattr(_trainer_mod, 'deepspeed_load_checkpoint', None)
            _orig_ds_load2 = getattr(_ds_mod, 'deepspeed_load_checkpoint', None)
            def _noop_ds_load(engine, ckpt_path):
                rank0_print(f"[INFO] Skipping deepspeed_load_checkpoint for adapter-only resume ({ckpt_path})")
            _trainer_mod.deepspeed_load_checkpoint = _noop_ds_load
            _ds_mod.deepspeed_load_checkpoint = _noop_ds_load
            try:
                trainer.train(resume_from_checkpoint=str(latest_ckpt))
            finally:
                if _orig_ds_load1 is not None:
                    _trainer_mod.deepspeed_load_checkpoint = _orig_ds_load1
                if _orig_ds_load2 is not None:
                    _ds_mod.deepspeed_load_checkpoint = _orig_ds_load2
    elif valid_resume_ckpts:
        # Full-model / LoRA checkpoints with DeepSpeed state — standard resume (sorted numerically by step).
        # Guard against power-cut half-written checkpoints: for LoRA + DeepSpeed, prefer checkpoints that
        # have BOTH DeepSpeed shards (global_step*) AND non_lora_trainables.bin (written last in _save_checkpoint).
        def _ckpt_step(p):
            return int(p.name.split("-")[1]) if len(p.name.split("-")) > 1 and p.name.split("-")[1].isdigit() else 0

        candidate_ckpts = valid_resume_ckpts
        if training_args.lora_enable and getattr(training_args, "deepspeed", None):
            complete_lora_ckpts = [
                c for c in valid_resume_ckpts
                if any(c.glob("global_step*")) and (c / "non_lora_trainables.bin").exists()
            ]
            if complete_lora_ckpts:
                skipped = [c.name for c in valid_resume_ckpts if c not in complete_lora_ckpts]
                if skipped:
                    rank0_print(f"[WARN] Ignoring incomplete checkpoint(s) lacking DeepSpeed shards or non_lora_trainables.bin: {skipped}")
                candidate_ckpts = complete_lora_ckpts
            else:
                ds_ckpts = [c for c in valid_resume_ckpts if any(c.glob("global_step*"))]
                if ds_ckpts:
                    candidate_ckpts = ds_ckpts

        latest_ckpt = max(candidate_ckpts, key=_ckpt_step)
        rank0_print(f"[INFO] Resuming training from checkpoint: {latest_ckpt}")
        if training_args.lora_enable and getattr(training_args, "deepspeed", None):
            import transformers.trainer as _trainer_mod
            import transformers.integrations.deepspeed as _ds_mod
            _orig_ds_load1 = getattr(_trainer_mod, 'deepspeed_load_checkpoint', None)
            _orig_ds_load2 = getattr(_ds_mod, 'deepspeed_load_checkpoint', None)
            def _non_strict_ds_load(deepspeed_engine, checkpoint_path):
                rank0_print(f"[INFO] Loading DeepSpeed LoRA checkpoint with load_module_strict=False ({checkpoint_path})")
                load_path, _ = deepspeed_engine.load_checkpoint(
                    checkpoint_path,
                    load_optimizer_states=True,
                    load_lr_scheduler_states=True,
                    load_module_strict=False,
                )
                if load_path is None:
                    raise ValueError(f"[deepspeed] failed to resume from checkpoint {checkpoint_path}")
                rank0_print(f"[SUCCESS] Resumed DeepSpeed LoRA checkpoint from {checkpoint_path}")
            _trainer_mod.deepspeed_load_checkpoint = _non_strict_ds_load
            _ds_mod.deepspeed_load_checkpoint = _non_strict_ds_load
            try:
                trainer.train(resume_from_checkpoint=str(latest_ckpt))
            finally:
                if _orig_ds_load1 is not None:
                    _trainer_mod.deepspeed_load_checkpoint = _orig_ds_load1
                if _orig_ds_load2 is not None:
                    _ds_mod.deepspeed_load_checkpoint = _orig_ds_load2
        else:
            trainer.train(resume_from_checkpoint=str(latest_ckpt))
    elif ckpts:
        # Checkpoint directory exists but without trainer_state.json (e.g. from previous run)
        latest_ckpt = max(ckpts, key=lambda p: int(p.name.split("-")[1]) if len(p.name.split("-")) > 1 and p.name.split("-")[1].isdigit() else 0)
        _load_adapter_from_ckpt(latest_ckpt)
        trainer.train()
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters()
        )
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))
    else:
        safe_save_model_for_hf_trainer(trainer=trainer,
                                       output_dir=training_args.output_dir)

    if training_args.local_rank in [0, -1] and not getattr(training_args, "tune_mm_mlp_adapter", False):
        _maybe_async_upload_checkpoint_to_gdrive(
            training_args.output_dir,
            training_args.output_dir,
            ckpt_name="final",
            exclude_checkpoints=True,
        )


if __name__ == "__main__":
    train()
