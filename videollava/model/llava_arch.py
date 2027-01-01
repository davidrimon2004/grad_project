#    Copyright 2023 Haotian Liu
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
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_image_tower, build_video_tower
from .multimodal_projector.builder import build_vision_projector

from videollava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if getattr(config, "mm_image_tower", None) is not None:
            self.image_tower = build_image_tower(config, delay_load=True)
        if getattr(config, "mm_video_tower", None) is not None:
            self.video_tower = build_video_tower(config, delay_load=True)
        if (getattr(config, "mm_image_tower", None) is not None or getattr(config, "mm_video_tower", None) is not None) and hasattr(config, "mm_hidden_size"):
            self.mm_projector = build_vision_projector(config)

            # Early-Fusion via Multi-Head Cross-Attention: text tokens query the
            # visual tokens directly, so every text embedding is refined with
            # fine-grained visual context before entering the LLM.
            num_heads = getattr(config, "mha_fusion_heads", 8)
            self.early_fusion_attn = nn.MultiheadAttention(
                embed_dim=config.hidden_size,
                num_heads=num_heads,
                dropout=0.0,
                batch_first=True
            )
            self.early_fusion_ln = nn.LayerNorm(config.hidden_size)
            self.early_fusion_kv_ln = nn.LayerNorm(config.hidden_size)
            # Gate v2: token-wise gating — one scalar per text token, conditioned
            # on both the text embedding and the cross-attention output.
            # Linear(2*d -> 1), zero-init => tanh(0)=0 => exact no-op at step 0.
            gate_linear = nn.Linear(2 * config.hidden_size, 1, bias=True)
            nn.init.zeros_(gate_linear.weight)
            nn.init.zeros_(gate_linear.bias)
            self.early_fusion_gate_linear = gate_linear

    def get_image_tower(self):
        image_tower = getattr(self, 'image_tower', None)
        if type(image_tower) is list:
            image_tower = image_tower[0]
        return image_tower

    def get_video_tower(self):
        video_tower = getattr(self, 'video_tower', None)
        if type(video_tower) is list:
            video_tower = video_tower[0]
        return video_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        # ==============================================
        image_tower = model_args.image_tower
        video_tower = model_args.video_tower
        assert image_tower is not None or video_tower is not None
        # ==============================================
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter

        # ==========================================================================

        self.config.mm_image_tower = image_tower
        if image_tower is not None:
            if self.get_image_tower() is None:
                image_tower = build_image_tower(model_args)

                if fsdp is not None and len(fsdp) > 0:
                    self.image_tower = [image_tower]
                else:
                    self.image_tower = image_tower
            else:
                if fsdp is not None and len(fsdp) > 0:
                    image_tower = self.image_tower[0]
                else:
                    image_tower = self.image_tower
                image_tower.load_model()

        self.config.mm_video_tower = video_tower
        if video_tower is not None:
            if self.get_video_tower() is None:
                video_tower = build_video_tower(model_args)

                if fsdp is not None and len(fsdp) > 0:
                    self.video_tower = [video_tower]
                else:
                    self.video_tower = video_tower
            else:
                if fsdp is not None and len(fsdp) > 0:
                    video_tower = self.video_tower[0]
                else:
                    video_tower = self.video_tower
                video_tower.load_model()

        # ==========================================================================

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, 'mm_projector_type', 'linear')
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        # ==========================================================================
        if image_tower is not None and video_tower is not None:  # TODO: support different hidden_size
            assert image_tower.hidden_size == video_tower.hidden_size
            self.config.mm_hidden_size = image_tower.hidden_size
        else:
            self.config.mm_hidden_size = max(getattr(image_tower, 'hidden_size', -1),
                                             getattr(video_tower, 'hidden_size', -1))
        # ===================================================================================

        if getattr(self, 'mm_projector', None) is None:
            self.mm_projector = build_vision_projector(self.config)
        else:
            # In case it is frozen by LoRA
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if getattr(self, 'early_fusion_attn', None) is None:
            num_heads = getattr(self.config, "mha_fusion_heads", 8)
            self.early_fusion_attn = nn.MultiheadAttention(
                embed_dim=self.config.hidden_size,
                num_heads=num_heads,
                dropout=0.0,
                batch_first=True
            )
        else:
            for p in self.early_fusion_attn.parameters():
                p.requires_grad = True

        if getattr(self, 'early_fusion_ln', None) is None:
            self.early_fusion_ln = nn.LayerNorm(self.config.hidden_size)
        else:
            for p in self.early_fusion_ln.parameters():
                p.requires_grad = True

        if getattr(self, 'early_fusion_kv_ln', None) is None:
            self.early_fusion_kv_ln = nn.LayerNorm(self.config.hidden_size)
        else:
            for p in self.early_fusion_kv_ln.parameters():
                p.requires_grad = True

        # Gate v2: token-wise gate linear (replaces scalar early_fusion_gate)
        if getattr(self, 'early_fusion_gate_linear', None) is None:
            gate_linear = nn.Linear(2 * self.config.hidden_size, 1, bias=True)
            nn.init.zeros_(gate_linear.weight)
            nn.init.zeros_(gate_linear.bias)
            self.early_fusion_gate_linear = gate_linear
        else:
            for p in self.early_fusion_gate_linear.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            proj_w = get_w(mm_projector_weights, 'mm_projector')
            proj_res = self.mm_projector.load_state_dict(proj_w)
            print(f"[INFO] Loaded mm_projector from {pretrain_mm_mlp_adapter}: {len(proj_w)} keys matched (missing={len(proj_res.missing_keys)}, unexpected={len(proj_res.unexpected_keys)})")
            early_attn_weights = get_w(mm_projector_weights, 'early_fusion_attn')
            if len(early_attn_weights) > 0:
                self.early_fusion_attn.load_state_dict(early_attn_weights)
            early_ln_weights = get_w(mm_projector_weights, 'early_fusion_ln')
            if len(early_ln_weights) > 0:
                self.early_fusion_ln.load_state_dict(early_ln_weights)
            early_kv_ln_weights = get_w(mm_projector_weights, 'early_fusion_kv_ln')
            if len(early_kv_ln_weights) > 0:
                self.early_fusion_kv_ln.load_state_dict(early_kv_ln_weights)
            # Gate v2: load token-wise gate linear weights
            gate_lin_weights = get_w(mm_projector_weights, 'early_fusion_gate_linear')
            if len(gate_lin_weights) > 0:
                self.early_fusion_gate_linear.load_state_dict(gate_lin_weights)

            early_total = (
                len(early_attn_weights)
                + len(early_ln_weights)
                + len(early_kv_ln_weights)
                + len(gate_lin_weights)
            )
            if early_total > 0:
                gate_w_norm = float(self.early_fusion_gate_linear.weight.detach().float().norm().item())
                gate_b_val = (
                    float(self.early_fusion_gate_linear.bias.detach().float().item())
                    if self.early_fusion_gate_linear.bias is not None and self.early_fusion_gate_linear.bias.numel() == 1
                    else 0.0
                )
                print(
                    f"[INFO] Loaded early_fusion from {pretrain_mm_mlp_adapter}: "
                    f"{early_total} keys matched (attn={len(early_attn_weights)}, "
                    f"ln={len(early_ln_weights)}, kv_ln={len(early_kv_ln_weights)}, "
                    f"gate_linear={len(gate_lin_weights)}), "
                    f"gate_v2(w_norm={gate_w_norm:.6f}, bias={gate_b_val:.6f})"
                )
            else:
                if getattr(model_args, "require_early_fusion_weights", False):
                    raise ValueError(
                        f"--require_early_fusion_weights is enabled, but '{pretrain_mm_mlp_adapter}' "
                        "contains 0 early_fusion_* keys. Pass a Stage 1 early-fusion checkpoint "
                        "(e.g. checkpoint-800/mm_projector.bin), or pass --require_early_fusion_weights False "
                        "for a scratch-fusion ablation."
                    )
                print(
                    f"[WARN] Loaded mm_projector from {pretrain_mm_mlp_adapter} with 0 early_fusion keys; "
                    "early_fusion_* remains at initial state."
                )


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_image_tower(self):
        return self.get_model().get_image_tower()

    def get_video_tower(self):
        return self.get_model().get_video_tower()

    def get_early_fusion_attn(self):
        model = self.get_model()
        attn = getattr(model, 'early_fusion_attn', None)
        if attn is None:
            num_heads = getattr(self.config, "mha_fusion_heads", 8)
            attn = nn.MultiheadAttention(
                embed_dim=self.config.hidden_size,
                num_heads=num_heads,
                dropout=0.0,
                batch_first=True
            )
            model.early_fusion_attn = attn
        return attn

    def get_early_fusion_ln(self):
        model = self.get_model()
        ln = getattr(model, 'early_fusion_ln', None)
        if ln is None:
            ln = nn.LayerNorm(self.config.hidden_size)
            model.early_fusion_ln = ln
        return ln

    def get_early_fusion_kv_ln(self):
        model = self.get_model()
        kv_ln = getattr(model, 'early_fusion_kv_ln', None)
        if kv_ln is None:
            kv_ln = nn.LayerNorm(self.config.hidden_size)
            model.early_fusion_kv_ln = kv_ln
        return kv_ln

    def get_early_fusion_gate_linear(self):
        """Return (and lazily create if missing) the token-wise gate linear layer."""
        model = self.get_model()
        gl = getattr(model, 'early_fusion_gate_linear', None)
        if gl is None:
            gl = nn.Linear(2 * self.config.hidden_size, 1, bias=True)
            nn.init.zeros_(gl.weight)
            nn.init.zeros_(gl.bias)
            model.early_fusion_gate_linear = gl
        return gl

    def cross_attention_fuse(self, text_embeds, visual_embeds):
        """
        Early-fusion via Multi-Head Cross-Attention with Gate v2.

        Every text token issues a query that attends over the *visual* token
        sequence for that sample. Gate v2 replaces the shared scalar gate with
        a token-wise gate: for each text token t,

            g_t  = tanh( gate_linear( [text_t ; attn_out_t] ) )   # scalar in (-1,1)
            out_t = text_t + g_t * attn_out_t

        The gate linear is initialised with all-zero weights and bias so that
        at step 0, g_t = tanh(0) = 0 for every token — an exact no-op.
        Each token learns *independently* how much of the visual context it
        needs, allowing, e.g., noun tokens to attend heavily while function
        words ignore the visual stream entirely.

        text_embeds:   [Nt, d] textual token embeddings for one sample
        visual_embeds: [Nv, d] projected visual token embeddings for the sample
        Returns fused textual embeddings: [Nt, d]
        """
        if text_embeds.shape[0] == 0 or visual_embeds.shape[0] == 0:
            return text_embeds

        attn_layer   = self.get_early_fusion_attn()
        ln_layer     = self.get_early_fusion_ln()
        kv_ln_layer  = self.get_early_fusion_kv_ln()
        gate_linear  = self.get_early_fusion_gate_linear()

        if (
            not torch.is_grad_enabled()
            and gate_linear.weight.detach().abs().max().item() == 0.0
            and (gate_linear.bias is None or gate_linear.bias.detach().abs().max().item() == 0.0)
        ):
            return text_embeds

        # Match incoming text_embeds dtype during eval (e.g. fp16 / 4-bit fp16) while
        # preserving bf16/fp16 training config when text_embeds isn't floating point.
        if text_embeds.dtype.is_floating_point:
            target_dtype = text_embeds.dtype
        elif getattr(self.config, 'bf16', False):
            target_dtype = torch.bfloat16
        elif getattr(self.config, 'fp16', False):
            target_dtype = torch.float16
        else:
            target_dtype = text_embeds.dtype

        if text_embeds.dtype != target_dtype:
            text_embeds = text_embeds.to(target_dtype)
        if visual_embeds.dtype != target_dtype:
            visual_embeds = visual_embeds.to(target_dtype)

        # Move sub-modules to the same device and dtype as the incoming tensors (DeepSpeed
        # may place individual param shards on different devices, or init in fp32).
        # Skip .to() on ZeRO-3 partitioned modules (hasattr(p, "ds_id")) — train.py already
        # casts them before ZeRO-3 init, and calling .to() mid-forward disrupts ZeRO-3 state.
        ref_param = next(attn_layer.parameters())
        target_device = text_embeds.device
        if not hasattr(ref_param, "ds_id") and (ref_param.device != target_device or ref_param.dtype != target_dtype):
            attn_layer.to(device=target_device, dtype=target_dtype)
            ref_param = next(attn_layer.parameters())
        ln_param = next(ln_layer.parameters())
        if not hasattr(ln_param, "ds_id") and (ln_param.device != target_device or ln_param.dtype != target_dtype):
            ln_layer.to(device=target_device, dtype=target_dtype)
        kv_ln_param = next(kv_ln_layer.parameters())
        if not hasattr(kv_ln_param, "ds_id") and (kv_ln_param.device != target_device or kv_ln_param.dtype != target_dtype):
            kv_ln_layer.to(device=target_device, dtype=target_dtype)
        gate_param = next(gate_linear.parameters())
        if not hasattr(gate_param, "ds_id") and (gate_param.device != target_device or gate_param.dtype != target_dtype):
            gate_linear.to(device=target_device, dtype=target_dtype)

        # Pre-LayerNorm on text queries and visual keys/values.
        # Keeps attention logits unit-variance regardless of sequence length.
        q  = ln_layer(
            text_embeds.unsqueeze(0).to(dtype=next(ln_layer.parameters()).dtype)
        ).to(dtype=ref_param.dtype)
        kv = kv_ln_layer(
            visual_embeds.unsqueeze(0).to(dtype=next(kv_ln_layer.parameters()).dtype)
        ).to(dtype=ref_param.dtype)

        # Cross-attention: text queries, visual keys/values.
        # No causal mask — text tokens may freely attend to any visual token.
        attn_out, _ = attn_layer(
            query=q, key=kv, value=kv,
            need_weights=False
        )  # [1, Nt, d]
        attn_out_t = attn_out.squeeze(0).to(target_dtype)  # [Nt, d]

        # ── Gate v2: token-wise gating ────────────────────────────────────────
        # Concatenate text embedding and attention output for each token.
        # gate_linear: Linear(2d -> 1, bias=True), zero-initialised.
        # g_t = tanh( w · [text_t; attn_out_t] + b ) ∈ (-1, 1)  per token
        # At step 0: w=0, b=0  =>  tanh(0)=0  =>  fused = text_embeds  (no-op)
        gate_input  = torch.cat(
            [text_embeds, attn_out_t], dim=-1
        ).to(next(gate_linear.parameters()).dtype)  # [Nt, 2d]
        gate_logits = gate_linear(gate_input)        # [Nt, 1]
        gate_vals   = torch.tanh(gate_logits).to(target_dtype)  # [Nt, 1]

        fused = text_embeds + gate_vals * attn_out_t  # [Nt, d]
        return fused

    def encode_images(self, images):
        """
        Encodes a batch of images through the frozen LanguageBind image tower,
        then projects to the LLM embedding space via mm_projector.

        Supports two input formats:
          - Raw pixels:            [B, 3, H, W]       -- normal path
          - Pre-computed features: [B, N_patches, D]  -- skips frozen encoder
            (produced by scripts/precompute_embeddings.py when --embed_cache_dir
             is passed to the training launcher)
        """
        proj = self.get_model().mm_projector
        proj_param = next(proj.parameters())
        proj_dtype = proj_param.dtype
        proj_device = proj_param.device

        if images.dim() == 3:
            # Pre-computed LanguageBind features [B, N_patches, encoder_dim]
            # The frozen encoder forward pass is intentionally skipped here.
            image_features = images.to(device=proj_device, dtype=proj_dtype)
            if image_features.shape[-1] == getattr(self.get_model().config, 'hidden_size', 4096):
                return image_features
        else:
            # Raw pixel tensors [B, 3, H, W] -- standard path
            with torch.no_grad():
                image_features = self.get_model().get_image_tower()(images)
            image_features = image_features.to(device=proj_device, dtype=proj_dtype)

        return proj(image_features)

    def encode_videos(self, videos):
        """
        Encodes a batch of videos through the frozen LanguageBind video tower,
        then projects to the LLM embedding space via mm_projector.

        Supports two input formats:
          - Raw pixels:            [B, C, T, H, W]       -- normal path
          - Pre-computed features: [B, T, N_patches, D]  -- skips frozen encoder
            (produced by scripts/precompute_embeddings.py when --embed_cache_dir
             is passed to the training launcher)
        """
        proj = self.get_model().mm_projector
        proj_param = next(proj.parameters())
        proj_dtype = proj_param.dtype
        proj_device = proj_param.device

        if videos.dim() == 4:
            # Pre-computed LanguageBind features [B, T, N_patches, encoder_dim]
            # The frozen encoder forward pass is intentionally skipped here.
            video_features = videos.to(device=proj_device, dtype=proj_dtype)
            if video_features.shape[-1] == getattr(self.get_model().config, 'hidden_size', 4096):
                return video_features
        else:
            # Raw pixel tensors [B, C, T, H, W] -- standard path
            with torch.no_grad():
                video_features = self.get_model().get_video_tower()(videos)  # [B, T, N, D]
            video_features = video_features.to(device=proj_device, dtype=proj_dtype)

        return proj(video_features)

    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels, images
    ):
        # ====================================================================================================
        image_tower = self.get_image_tower()
        video_tower = self.get_video_tower()
        has_vision = (
            image_tower is not None
            or video_tower is not None
            or getattr(self.get_model(), 'mm_projector', None) is not None
        )
        if (not has_vision) or images is None or input_ids.shape[1] == 1:
            if past_key_values is not None and has_vision and images is not None and input_ids.shape[1] == 1:
                past_len = (
                    past_key_values.get_seq_length()
                    if hasattr(past_key_values, 'get_seq_length')
                    else past_key_values[-1][-1].shape[-2]
                )
                target_shape = past_len + 1
                if attention_mask is None:
                    attention_mask = torch.ones(
                        (input_ids.shape[0], target_shape),
                        dtype=torch.long,
                        device=input_ids.device,
                    )
                elif target_shape > attention_mask.shape[1]:
                    attention_mask = torch.cat((attention_mask, torch.ones(
                        (attention_mask.shape[0], target_shape - attention_mask.shape[1]),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device
                    )), dim=1)
                position_ids = torch.sum(attention_mask, dim=1).unsqueeze(-1) - 1
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        '''
            images is a list of tensors per sample; each item can be:
              - Raw image:                [3, H, W]           (ndim == 3, shape[0] == 3, shape[1] == shape[2])
              - Pre-computed image feat:  [N_patches, D]      (ndim == 2)
              - Raw video:                [3, T, H, W]        (ndim == 4)
              - Pre-computed video feat:  [T, N_patches, D]   (ndim == 3, not a raw RGB image)
        '''
        def _is_raw_image_tensor(t: torch.Tensor) -> bool:
            return t.ndim == 3 and t.shape[0] == 3 and t.shape[1] == t.shape[2]

        precomp_image_idx = [idx for idx, img in enumerate(images) if img.ndim == 2]
        raw_image_idx = [idx for idx, img in enumerate(images) if _is_raw_image_tensor(img)]
        precomp_video_idx = [idx for idx, img in enumerate(images) if img.ndim == 3 and not _is_raw_image_tensor(img)]
        raw_video_idx = [idx for idx, img in enumerate(images) if img.ndim == 4]

        precomp_images_minibatch = None
        raw_images_minibatch = torch.stack([images[idx] for idx in raw_image_idx]) if raw_image_idx else []
        precomp_videos_minibatch = torch.stack([images[idx] for idx in precomp_video_idx]) if precomp_video_idx else []
        raw_videos_minibatch = torch.stack([images[idx] for idx in raw_video_idx]) if raw_video_idx else []

        tmp_image_features = [None] * len(images)

        proj = self.get_model().mm_projector
        proj_param = next(proj.parameters())
        proj_dtype = proj_param.dtype
        proj_device = proj_param.device
        hidden_size = getattr(self.get_model().config, 'hidden_size', 4096)

        unproj_image_slots = [None] * len(images)

        # 1a. Pre-computed image features [N_patches, D] -> skips frozen LanguageBind tower
        for pos in precomp_image_idx:
            feat = images[pos]
            if feat.shape[-1] == hidden_size:
                tmp_image_features[pos] = feat.to(device=proj_device, dtype=proj_dtype)
            else:
                unproj_image_slots[pos] = feat

        # 1b. Raw pixel images [mini_b, 3, H, W] -> runs LanguageBind image tower (ZeRO-3 synchronized)
        use_embed_cache = getattr(self.config, 'use_embed_cache', False)
        has_raw_img = getattr(raw_images_minibatch, 'ndim', 0) == 4
        any_raw_img = has_raw_img
        if (
            image_tower is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            flag = torch.tensor([1 if has_raw_img else 0], device=self.device, dtype=torch.int32)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            any_raw_img = bool(flag.item() > 0)

        if has_raw_img:
            if image_tower is not None:
                with torch.no_grad():
                    raw_img_feats = image_tower(raw_images_minibatch)  # [mini_b, l, encoder_dim]
            else:
                mm_dim = getattr(self.get_model().config, 'mm_hidden_size', 1024)
                raw_img_feats = torch.randn(len(raw_image_idx), 1, mm_dim, device=self.device)
            for i, pos in enumerate(raw_image_idx):
                unproj_image_slots[pos] = raw_img_feats[i]
        elif image_tower is not None and any_raw_img:
            # ZeRO-3: the frozen image tower is only called when at least one rank holds
            # a raw image; run a throw-away forward pass on image_tower alone so parameter
            # all-gathers match without calling mm_projector twice.
            with torch.no_grad():
                _ = image_tower(torch.zeros(1, 3, 224, 224, device=self.device, dtype=torch.float32))

        # 1c. Project all unprojected image features in a single batched mm_projector call
        unproj_positions = [pos for pos, feat in enumerate(unproj_image_slots) if feat is not None]
        if unproj_positions:
            patch_counts = [unproj_image_slots[pos].shape[0] for pos in unproj_positions]
            flat_unproj = torch.cat(
                [unproj_image_slots[pos].to(device=proj_device, dtype=proj_dtype) for pos in unproj_positions],
                dim=0,
            )
            flat_proj = proj(flat_unproj)
            for pos, proj_chunk in zip(unproj_positions, torch.split(flat_proj, patch_counts, dim=0)):
                tmp_image_features[pos] = proj_chunk

        # 2a. Pre-computed video features [mini_b, T, N_patches, D] -> skips frozen LanguageBind video tower
        if getattr(precomp_videos_minibatch, 'ndim', 0) == 4:
            precomp_vid_feats = self.encode_videos(precomp_videos_minibatch)  # [mini_b, T, l, c]
            for i, pos in enumerate(precomp_video_idx):
                t = precomp_vid_feats[i].shape[0]
                tmp_image_features[pos] = [precomp_vid_feats[i][j] for j in range(t)]

        # 2b. Raw pixel videos [mini_b, 3, T, H, W] -> runs LanguageBind video tower + mm_projector
        if getattr(raw_videos_minibatch, 'ndim', 0) == 5:
            video_features_minibatch = self.encode_videos(raw_videos_minibatch)  # [mini_b, t, l, c]
            for i, pos in enumerate(raw_video_idx):
                t = video_features_minibatch[i].shape[0]
                tmp_image_features[pos] = [video_features_minibatch[i][j] for j in range(t)]
        elif video_tower is not None and getattr(video_tower, 'is_loaded', False) and not use_embed_cache:
            # Same as above, for ranks whose batch has no video.
            _ = self.encode_videos(
                torch.zeros(1, 3, 8, 224, 224, device=self.device, dtype=torch.float32)
            )

        new_tmp = []
        for image in tmp_image_features:
            # print(len(new_tmp), len(image))
            if isinstance(image, list):
                t = len(image)
                for i in range(t):
                    new_tmp.append(image[i])
                # print('add video')
            else:
                new_tmp.append(image)
        image_features = new_tmp
        # print(len(image_features), *[i.shape for i in image_features])
        # print(len(image_features), image_features[0].shape)
        # ====================================================================================================

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- TODO: double check
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            # print(num_images, cur_input_ids)
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                if torch.is_grad_enabled() and cur_input_embeds_1.shape[0] > 0 and cur_image_features.shape[0] > 0:
                    # Zero-effect dummy pass so ZeRO-3 all-gathers and backward hooks for
                    # early_fusion_* and mm_projector stay synchronized across ranks holding text-only samples.
                    # Use zero-scaled scalar addition instead of [0:0] concat so [:max_len] truncation
                    # or 0-row SliceBackward cannot skip out_proj.bias in ZeRO-3 backward tracing.
                    dummy_fused = self.cross_attention_fuse(cur_input_embeds_1[:1], cur_image_features[:1])
                    zero_anchor = (
                        dummy_fused.sum().to(cur_input_embeds_1.dtype)
                        + cur_image_features.sum().to(cur_input_embeds_1.dtype)
                    ) * 0.0
                    cur_input_embeds = cur_input_embeds_1 + zero_anchor
                else:
                    cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    # print(cur_image_idx)
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            # --- Early Fusion: Multi-Head Cross-Attention (text queries, visual keys/values) ---
            if num_images > 0:
                visual_chunks = [c for idx, c in enumerate(cur_new_input_embeds) if idx % 2 == 1]
                all_visual = torch.cat(visual_chunks, dim=0)
                text_indices = list(range(0, len(cur_new_input_embeds), 2))
                text_chunks = [cur_new_input_embeds[idx] for idx in text_indices]
                text_sizes = [c.shape[0] for c in text_chunks]
                if sum(text_sizes) > 0:
                    all_text = torch.cat(text_chunks, dim=0)
                    fused_all_text = self.cross_attention_fuse(all_text, all_visual)
                    fused_text_chunks = torch.split(fused_all_text, text_sizes, dim=0)
                    for idx, fused_chunk in zip(text_indices, fused_text_chunks):
                        cur_new_input_embeds[idx] = fused_chunk
                elif torch.is_grad_enabled() and all_visual.shape[0] > 0:
                    # Edge case: image-only sequence with 0 text tokens; keep ZeRO-3 in lockstep
                    dummy_fused = self.cross_attention_fuse(all_visual[:1].detach(), all_visual[:1])
                    cur_new_input_embeds[1] = (
                        cur_new_input_embeds[1]
                        + dummy_fused.sum().to(cur_new_input_embeds[1].dtype) * 0.0
                    )
            # --------------------------------------------------------------------------------

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Safety net: visual features may have been produced in fp32 by a
        # lazily-created projector; the LLM expects its own dtype.
        _embed_dtype = self.get_model().embed_tokens.weight.dtype
        new_input_embeds = [x.to(_embed_dtype) for x in new_input_embeds]

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)
        embed_dtype = self.get_model().embed_tokens.weight.dtype
        target_dtype = (
            embed_dtype
            if embed_dtype.is_floating_point
            else (torch.bfloat16 if getattr(self.config, 'bf16', False) else torch.float16)
        )
        if new_input_embeds.dtype != target_dtype:
            new_input_embeds = new_input_embeds.to(target_dtype)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        del precomp_images_minibatch, raw_images_minibatch, precomp_videos_minibatch, raw_videos_minibatch
        del tmp_image_features, new_tmp, new_input_embeds_padded
        if os.environ.get("VIDEOLLAVA_EMPTY_CACHE_EVERY_STEP", "0") == "1" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location='cpu')
                embed_tokens_weight = mm_projector_weights['model.embed_tokens.weight']
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False