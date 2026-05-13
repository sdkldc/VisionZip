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
# ------------------------------------------------------------------------
# Modified from LLaVA (https://github.com/haotian-liu/LLaVA)
# Copyright 2024 Senqiao Yang
# ------------------------------------------------------------------------
import torch
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPAttention, CLIPEncoder

from .utils import CLIPAttention_forward, CLIP_EncoderLayer_forward, identify_tokens, inject_bias



class CLIPVisionTower_VisionZip(nn.Module):


    @torch.no_grad()
    def forward(self, images):

        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True, output_attentions=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)

        # 핵심
        else:
            # 최종 hidden states와 attention weights를 가져옵니다.
            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True, output_attentions=True)
            # -2 Layer의 attnention과 hidden states를 가져옵니다.
            attn_weights  = image_forward_outs.attentions[-2]
            hidden_states = image_forward_outs.hidden_states[-2]
            metric = self.vision_tower.vision_model.encoder.layers[-2].metric
            dominant_num =  self.vision_tower._info["dominant"]
            contextual_num = self.vision_tower._info["contextual"]

            ## Dominant Visual Tokens
            cls_idx = 0
            # shape: (batch_size, num_heads, seq_len, seq_len)
            cls_attention = attn_weights[:, :, cls_idx, cls_idx+1:]  
            # cls 토큰의 attention을 시퀀스 길이 방향으로 합산
            cls_attention_sum = cls_attention.sum(dim=1)  
            # dominant_num개의 토큰을 선택하기 위한 top-k 인덱스를 계산1
            topk_indices = cls_attention_sum.topk(dominant_num, dim=1).indices + 1
            all_indices = torch.cat([torch.zeros((hidden_states.shape[0], 1), dtype=topk_indices.dtype, device=topk_indices.device), topk_indices], dim=1)
            
            mask = torch.ones_like(hidden_states[:, :, 0], dtype=torch.bool, device=metric.device).scatter_(1, all_indices, False)
            dominant_tokens = hidden_states.masked_select(~mask.unsqueeze(-1)).view(hidden_states.shape[0], dominant_num + 1, hidden_states.shape[2])
            
            ### Filter
            metric_filtered = metric[mask].view(hidden_states.shape[0], hidden_states.shape[1] - (dominant_num + 1), metric.shape[2])

            hidden_states_filtered = hidden_states.masked_select(mask.unsqueeze(-1)).view(hidden_states.shape[0], hidden_states.shape[1] - (dominant_num +1), hidden_states.shape[2])  
            
            metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True) 

            ## Contextual Visual Tokens
            step = max(1, metric_normalized.shape[1] // contextual_num)
            target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[:contextual_num]
            target_tokens = metric_normalized[:, target_indices, :]

            tokens_to_merge = metric_normalized[:, ~torch.isin(torch.arange(metric_normalized.shape[1], device=metric_normalized.device), target_indices), :]
            similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
            assign_one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual_num, dtype=hidden_states_filtered.dtype, device=metric_normalized.device)
            assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
            counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
            hidden_to_merge = hidden_states_filtered[:, ~torch.isin(torch.arange(hidden_states_filtered.shape[1], device=hidden_states_filtered.device), target_indices), :]
            aggregated_hidden = torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge) / counts
            target_hidden = hidden_states_filtered[:, target_indices, :]  
            
            contextual_tokens = target_hidden + aggregated_hidden

            # Merge with target hidden states and concatenate
            hidden_states_save = torch.cat([dominant_tokens, contextual_tokens], dim=1).to(images.dtype)

        # dominant_tokens와 contextual_tokens를 합쳐 최종 hidden states를 만듬
        # all_indices는 dominant tokens와 contextual tokens의 인덱스를 포함하는 텐서. 원래 시퀀스에서 선택된 토큰들의 위치를 나타냅니다.
        return hidden_states_save, all_indices

        # return hidden_states_save, hidden_states, all_indices


# ---------------------------------------------------------------------------
# AbsorbZip: 레이어별 직접 제어 + learnable bias 주입
# ---------------------------------------------------------------------------

class CLIPVisionTower_AbsorbZip(nn.Module):
    """
    AbsorbZip 전용 CLIPVisionTower.forward 구현체.

    monkey-patch 방식으로 CLIPVisionTower.forward 를 교체한다.
    따라서 self 는 CLIPVisionTower (LLaVA 래퍼) 인스턴스이고,
    아래 속성들이 이미 설정되어 있어야 한다:
      - self.vision_tower        : CLIPVisionModel
      - self.vision_tower._info  : apply_info_absorbzip 이 주입한 dict
          {"r", "identify_layer", "dominant", "contextual",
           "dominant_selection", "mmr_alpha", "bias_mode"}
      - self.bias_module         : AbsorbZipBias (step 7 에서 등록)
    """

    def forward(self, images):
        if type(images) is list:
            return [
                self.forward(img.to(device=self.device, dtype=self.dtype).unsqueeze(0))
                for img in images
            ]

        vit    = self.vision_tower.vision_model   # CLIPVisionTransformer
        layers = vit.encoder.layers               # 24개 CLIPEncoderLayer
        info   = self.vision_tower._info

        identify_layer = info["identify_layer"]
        dominant_num   = info["dominant"]
        contextual_num = info["contextual"]
        dominant_selection = info.get("dominant_selection", "topk")
        mmr_alpha = info.get("mmr_alpha", 0.7)
        bias_mode = info.get("bias_mode", "both")
        vision_prompt_enable = info.get("vision_prompt_enable", False)
        vision_prompt_num = info.get("vision_prompt_num", 4)
        vision_prompt_pass_to_llm = info.get("vision_prompt_pass_to_llm", False)
        vision_prompt_lora_route = info.get("vision_prompt_lora_route", "none")
        prune_layer    = len(layers) - 2          # 22 (CLIP ViT-L/14 기준)
        bias_module    = self.bias_module         # AbsorbZipBias
        capture_cls_distill = bool(getattr(self, "_absorbzip_capture_cls_distill", False))
        cls_distill_space = getattr(self, "_absorbzip_cls_distill_space", "cls_final")
        self._last_absorbzip_cls_proj_feature = None
        self._last_absorbzip_cls_final_feature = None

        # CLIP_EncoderLayer_forward 의 pop(0) 메커니즘용: 매 forward 마다 초기화
        info["r"] = [0] * len(layers)

        # ── 1. Patch embedding + pre-layernorm ──────────────────────────────
        hidden_states = vit.embeddings(images.to(device=self.device, dtype=self.dtype))
        hidden_states = vit.pre_layrnorm(hidden_states)

        kept_mask = None  # identify_layer 처리 후 설정됨
        prompt_mask = None
        patch_mask = None

        # ── 2. Layer-by-layer encoder loop ─────────────────────────────────
        for i, layer in enumerate(layers):
            if i > prune_layer:
                break   # layer 23(-1)은 실행하지 않음

            if kept_mask is not None:
                lora_route_mask = torch.ones_like(kept_mask, dtype=torch.bool)
                lora_route_mask[:, 0] = False
                layer.self_attn._absorbzip_kept_mask = kept_mask
                layer.self_attn._absorbzip_lora_route_mask = lora_route_mask
                layer.self_attn._absorbzip_prompt_mask = prompt_mask
                layer.self_attn._absorbzip_vision_prompt_lora_route = vision_prompt_lora_route
            else:
                layer.self_attn._absorbzip_kept_mask = None
                layer.self_attn._absorbzip_lora_route_mask = None
                layer.self_attn._absorbzip_prompt_mask = None
                layer.self_attn._absorbzip_vision_prompt_lora_route = "none"

            # Bias 주입: identify_layer 이후 ~ prune_layer 직전 (prune_layer 포함)
            # kept_mask is not None ↔ identify_layer 처리가 끝난 상태
            # CLS는 kept/pruned patch token이 아니므로 bias 주입에서 제외한다.
            if kept_mask is not None:
                bias_idx = i - identify_layer - 1
                cls_states = hidden_states[:, :1, :]
                if vision_prompt_enable:
                    patch_states = inject_bias(
                        hidden_states[:, 1:, :],
                        kept_mask[:, 1:],
                        bias_module.r_bias[bias_idx],
                        bias_module.p_bias[bias_idx],
                        bias_mode=bias_mode,
                        patch_mask=patch_mask[:, 1:],
                    )
                else:
                    patch_states = inject_bias(
                        hidden_states[:, 1:, :],
                        kept_mask[:, 1:],
                        bias_module.r_bias[bias_idx],
                        bias_module.p_bias[bias_idx],
                        bias_mode=bias_mode,
                    )
                hidden_states = torch.cat([cls_states, patch_states], dim=1)

            # 레이어 실행 (identify_layer 에서만 attention weight 수집)
            layer_out = layer(
                hidden_states, None, None,
                output_attentions=(i == identify_layer),
            )
            hidden_states = layer_out[0]

            # 식별 레이어: 선택 규칙(topk/mmr/div/cls_div)으로 kept / pruned 분류
            if i == identify_layer:
                kept_mask, _ = identify_tokens(
                    layer_out[1],
                    dominant_num,
                    contextual_num,
                    key_states=layer_out[2] if len(layer_out) > 2 else None,
                    token_states=hidden_states,
                    dominant_selection=dominant_selection,
                    mmr_alpha=mmr_alpha,
                )
                if vision_prompt_enable:
                    B, S, D = hidden_states.shape
                    prompt_tokens = self.prompt_module(B).to(
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )
                    hidden_states = torch.cat([hidden_states, prompt_tokens], dim=1)

                    prompt_mask = torch.zeros(
                        B,
                        S + vision_prompt_num,
                        dtype=torch.bool,
                        device=hidden_states.device,
                    )
                    prompt_mask[:, S:] = True

                    patch_mask = torch.ones_like(prompt_mask, dtype=torch.bool)
                    patch_mask[:, 0] = False
                    patch_mask[:, S:] = False

                    prompt_kept = torch.zeros(
                        B,
                        vision_prompt_num,
                        dtype=torch.bool,
                        device=hidden_states.device,
                    )
                    kept_mask = torch.cat([kept_mask, prompt_kept], dim=1)

        if capture_cls_distill:
            # CLS distill은 pruning 직전의 전체 토큰 표현에서만 추출한다.
            if cls_distill_space == "cls_proj":
                self._last_absorbzip_cls_proj_feature = hidden_states[:, 0, :].to(images.dtype)
            if cls_distill_space == "cls_final" and prune_layer + 1 < len(layers):
                final_layer = layers[prune_layer + 1]
                final_layer.self_attn._absorbzip_kept_mask = None
                final_layer.self_attn._absorbzip_lora_route_mask = None
                final_layer.self_attn._absorbzip_prompt_mask = None
                final_layer.self_attn._absorbzip_vision_prompt_lora_route = "none"
                final_out = final_layer(
                    hidden_states,
                    None,
                    None,
                    output_attentions=False,
                )[0]
                self._last_absorbzip_cls_final_feature = final_out[:, 0, :].to(images.dtype)

        # ── 3. Pruning: kept patch 토큰만 추출 ─────────────────────────────
        # hidden_states : (B, S, D) — 전체 토큰 포함
        # kept_mask      : (B, S) bool — True 위치만 남김
        # CLS는 token selection / later-layer attention에는 유지하지만,
        # LLaVA의 기본 patch feature 경로와 맞추기 위해 projector 입력에서는 제외한다.
        kept_mask = kept_mask.clone()
        kept_mask[:, 0] = False
        B, _, D   = hidden_states.shape
        num_kept  = int(kept_mask[0].sum())       # 배치 전체 동일 (identify_tokens 보장)
        hidden_states_kept = (
            hidden_states[kept_mask]
            .view(B, num_kept, D)
            .to(images.dtype)
        )

        if vision_prompt_enable and vision_prompt_pass_to_llm:
            prompt_tokens = hidden_states[:, -vision_prompt_num:, :].to(images.dtype)
            hidden_states_kept = torch.cat([hidden_states_kept, prompt_tokens], dim=1)

        return hidden_states_kept
