import torch
import torch.nn as nn
import torch.nn.functional as F

# 허깅페이스의 CLIP 모델과 관련된 클래스들을 가져옵니다.
from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
from typing import Any, Optional, Tuple, Union, List
from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPAttention, CLIPVisionTransformer, CLIPEncoder
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, ImageClassifierOutput


def _projection_forward(module, hidden_states: torch.Tensor) -> torch.Tensor:
    if getattr(module, "supports_absorbzip_token_routing", False):
        parent_ref = getattr(module, "_absorbzip_parent_attn_ref", None)
        attn_module = parent_ref() if parent_ref is not None else None
        token_mask = getattr(attn_module, "_absorbzip_kept_mask", None)
        route_mask = getattr(attn_module, "_absorbzip_lora_route_mask", None)
        prompt_mask = getattr(attn_module, "_absorbzip_prompt_mask", None)
        prompt_lora_route = getattr(attn_module, "_absorbzip_vision_prompt_lora_route", "none")
        return module(
            hidden_states,
            token_mask=token_mask,
            route_mask=route_mask,
            prompt_mask=prompt_mask,
            prompt_lora_route=prompt_lora_route,
        )
    return module(hidden_states)


# main./py에서 호출
def CLIPAttention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    causal_attention_mask: Optional[torch.Tensor] = None,
    output_attentions: Optional[bool] = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    """Input shape: Batch x Time x Channel"""

    bsz, tgt_len, embed_dim = hidden_states.size()

    # get query proj
    query_states = _projection_forward(self.q_proj, hidden_states) * self.scale
    key_states = self._shape(_projection_forward(self.k_proj, hidden_states), -1, bsz)
    raw_key_states = key_states.clone()
    value_states = self._shape(_projection_forward(self.v_proj, hidden_states), -1, bsz)

    proj_shape = (bsz * self.num_heads, -1, self.head_dim)
    query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
    key_states = key_states.view(*proj_shape)
    value_states = value_states.view(*proj_shape)

    src_len = key_states.size(1)
    attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))

    if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
        raise ValueError(
            f"Attention weights should be of size {(bsz * self.num_heads, tgt_len, src_len)}, but is"
            f" {attn_weights.size()}"
        )

    # apply the causal_attention_mask first
    if causal_attention_mask is not None:
        if causal_attention_mask.size() != (bsz, 1, tgt_len, src_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is"
                f" {causal_attention_mask.size()}"
            )
        attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + causal_attention_mask
        attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

    if attention_mask is not None:
        if attention_mask.size() != (bsz, 1, tgt_len, src_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is {attention_mask.size()}"
            )
        attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + attention_mask
        attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)



    attn_weights = nn.functional.softmax(attn_weights, dim=-1)

    if output_attentions:
        # this operation is a bit akward, but it's required to
        # make sure that attn_weights keeps its gradient.
        # In order to do so, attn_weights have to reshaped
        # twice and have to be reused in the following
        attn_weights_reshaped = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
        attn_weights = attn_weights_reshaped.view(bsz * self.num_heads, tgt_len, src_len)
    else:
        attn_weights_reshaped = None

    attn_probs = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

    attn_output = torch.bmm(attn_probs, value_states)

    if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, tgt_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
    attn_output = attn_output.transpose(1, 2)
    attn_output = attn_output.reshape(bsz, tgt_len, embed_dim)

    attn_output = _projection_forward(self.out_proj, attn_output)

    return attn_output, attn_weights_reshaped, raw_key_states.mean(1), raw_key_states

def CLIP_EncoderLayer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    causal_attention_mask: torch.Tensor,
    output_attentions: Optional[bool] = False,
) -> Tuple[torch.FloatTensor]:
    """
    Args:
        hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
        attention_mask (`torch.FloatTensor`): attention mask of size
            `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            `(config.encoder_attention_heads,)`.
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more detail.
    """
    residual = hidden_states

    hidden_states = self.layer_norm1(hidden_states)


    hidden_states, attn_weights, metric, key_states = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        causal_attention_mask=causal_attention_mask,
        output_attentions=output_attentions,
    )
    
    hidden_states = residual + hidden_states
    
    r = self._info["r"].pop(0)
    if r > 0:
        self.metric = metric    
    residual = hidden_states
    hidden_states = self.layer_norm2(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states

    outputs = (hidden_states,)

    if output_attentions:
        outputs += (attn_weights, key_states)

    return outputs


def parse_r(num_layers: int, r: Union[List[int], Tuple[int, float], int]) -> List[int]:
    """
    Copy from the TOME. 
    https://github.com/facebookresearch/ToMe

    Process a constant r or r schedule into a list for use internally.

    r can take the following forms:
     - int: A constant number of tokens per layer.
     - Tuple[int, float]: A pair of r, inflection.
       Inflection describes there the the reduction / layer should trend
       upward (+1), downward (-1), or stay constant (0). A value of (r, 0)
       is as providing a constant r. (r, -1) is what we describe in the paper
       as "decreasing schedule". Any value between -1 and +1 is accepted.
     - List[int]: A specific number of tokens per layer. For extreme granularity.
    """
    inflect = 0
    if isinstance(r, list):
        if len(r) < num_layers:
            r = r + [0] * (num_layers - len(r))
        return list(r)
    elif isinstance(r, tuple):
        r, inflect = r

    min_val = int(r * (1.0 - inflect))
    max_val = 2 * r - min_val
    step = (max_val - min_val) / (num_layers - 1)

    return [int(min_val + step * i) for i in range(num_layers)]

def make_tome_class(transformer_class):
    class VisionZipTransformer(transformer_class):
        """
        Modifications:
        - Initialize r, token size, and token sources.
        """
            
        def forward(self, *args, **kwdargs) -> torch.Tensor:
            self._info["r"] = parse_r(len(self.vision_model.encoder.layers), self.r)
            # self._info["r"] = self.r

            self._info["size"] = None
            self._info["source"] = None

            return super().forward(*args, **kwdargs)

    return VisionZipTransformer

def apply_info_absorbzip(
    model,
    dominant_num,
    contextual_num,
    identify_layer,
    dominant_selection="topk",
    mmr_alpha=0.7,
    bias_mode="both",
    vision_prompt_enable=False,
    vision_prompt_num=4,
    vision_prompt_pass_to_llm=False,
    vision_prompt_lora_route="none",
):
    """
    model: CLIPVisionModel (model.model.vision_tower.vision_tower)

    AbsorbZip 전용 _info 설정:
      - identify_layer : attention을 수집해 kept/pruned를 결정하는 레이어 인덱스
      - dominant/contextual: 최종 kept 토큰 수
      - dominant_selection: "topk", "mmr", "div" 또는 "cls_div"
      - mmr_alpha: MMR/CLS-Div 사용 시 attention 중요도 가중치
      - bias_mode: "both"이면 kept/pruned 모두, "prune_only"이면 pruned에만,
                   "none"이면 bias 주입 없음
      - vision_prompt_*: identify_layer 이후 vision self-attention에 삽입할
                         learnable prompt 설정
      - r: 레이어당 팝 횟수 (AbsorbZip은 모두 0 → metric 저장 안 함)
    """
    model._info = {
        "r": [0] * len(model.vision_model.encoder.layers),
        "identify_layer": identify_layer,
        "dominant": dominant_num,
        "contextual": contextual_num,
        "dominant_selection": dominant_selection,
        "mmr_alpha": mmr_alpha,
        "bias_mode": bias_mode,
        "vision_prompt_enable": vision_prompt_enable,
        "vision_prompt_num": vision_prompt_num,
        "vision_prompt_pass_to_llm": vision_prompt_pass_to_llm,
        "vision_prompt_lora_route": vision_prompt_lora_route,
    }
    for module in model.modules():
        if isinstance(module, CLIPEncoderLayer):
            module._info = model._info


def apply_info(model, dominant_num, contextual_num):

    VisionZipTransformer = make_tome_class(model.__class__)

    model.__class__ = VisionZipTransformer
    model.r = [0 for i in range(22)]+ [1]+[0]

    model._info = {
        "r": [model.r],
        "dominant":dominant_num,
        "contextual":contextual_num,
    }
    for module in model.modules():
        if isinstance(module, CLIPEncoderLayer):
            module._info = model._info


# ---------------------------------------------------------------------------
# AbsorbZip: 중간 레이어 attention 기반 토큰 식별
# ---------------------------------------------------------------------------

def compute_sim_matrix(key_states: torch.Tensor) -> torch.Tensor:
    """
    key_states: (B, H, S, D_head)
    return:     (B, S-1, S-1) — CLS를 제외한 patch token 유사도 행렬
    """
    if key_states.dim() != 4:
        raise ValueError(
            f"key_states must have shape (B, H, S, D_head), got {tuple(key_states.shape)}"
        )

    key_avg = key_states.mean(dim=1)       # (B, S, D_head)
    key_patch = key_avg[:, 1:, :]          # (B, S-1, D_head)
    head_dim = key_patch.size(-1)

    sim_matrix = torch.bmm(
        key_patch.float(),
        key_patch.float().transpose(1, 2),
    ) / (head_dim ** 0.5)

    return F.softmax(sim_matrix, dim=-1)


def mmr_select(
    cls_scores: torch.Tensor,
    sim_matrix: torch.Tensor,
    num_keep: int,
    alpha: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    단일 이미지의 patch token에 대해 MMR로 keep/prune 인덱스를 반환한다.

    cls_scores와 반환 인덱스는 모두 CLS를 제외한 patch-local index 기준이다.
    """
    num_tokens = cls_scores.shape[0]
    num_keep = min(int(num_keep), num_tokens)

    if num_keep <= 0:
        empty = torch.empty(0, dtype=torch.long, device=cls_scores.device)
        return empty, torch.arange(num_tokens, dtype=torch.long, device=cls_scores.device)

    selected = []
    candidate_mask = torch.ones(num_tokens, dtype=torch.bool, device=cls_scores.device)

    for _ in range(num_keep):
        if not selected:
            best_idx = int(cls_scores.argmax().item())
        else:
            candidates = torch.where(candidate_mask)[0]
            selected_idx = torch.tensor(selected, dtype=torch.long, device=cls_scores.device)
            redundancy = sim_matrix[candidates][:, selected_idx].max(dim=-1).values
            mmr_scores = alpha * cls_scores[candidates].float() - (1.0 - alpha) * redundancy
            best_idx = int(candidates[mmr_scores.argmax()].item())

        selected.append(best_idx)
        candidate_mask[best_idx] = False

    keep = torch.tensor(selected, dtype=torch.long, device=cls_scores.device)
    prune = torch.where(candidate_mask)[0]
    return keep, prune


def mmr_token_selection(
    cls_scores: torch.Tensor,
    key_states: torch.Tensor,
    num_keep: int,
    alpha: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    cls_scores: (B, S-1), key_states: (B, H, S, D_head)
    return:     patch-local keep/prune indices, shapes (B, K), (B, S-1-K)
    """
    sim_matrix = compute_sim_matrix(key_states)

    keep_indices = []
    prune_indices = []
    for batch_idx in range(cls_scores.size(0)):
        keep, prune = mmr_select(
            cls_scores=cls_scores[batch_idx],
            sim_matrix=sim_matrix[batch_idx],
            num_keep=num_keep,
            alpha=alpha,
        )
        keep_indices.append(keep)
        prune_indices.append(prune)

    return torch.stack(keep_indices, dim=0), torch.stack(prune_indices, dim=0)


def div_select(
    token_states: torch.Tensor,
    num_keep: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    단일 이미지의 patch token에 대해 DivPrune 규칙으로 keep/prune 인덱스를 반환한다.

    token_states와 반환 인덱스는 모두 CLS를 제외한 patch-local index 기준이다.
    DivPrune 원 구현과 동일하게 cosine distance 기반 max-min diversity selection을
    사용하되, degenerate case에서 같은 토큰이 중복 선택되지 않도록 selected 후보를
    마스킹한다.
    """
    if token_states.dim() != 2:
        raise ValueError(
            f"token_states must have shape (S, D), got {tuple(token_states.shape)}"
        )

    num_tokens = token_states.shape[0]
    num_keep = min(int(num_keep), num_tokens)

    if num_keep <= 0:
        empty = torch.empty(0, dtype=torch.long, device=token_states.device)
        return empty, torch.arange(num_tokens, dtype=torch.long, device=token_states.device)

    if num_tokens == 1:
        keep = torch.zeros(1, dtype=torch.long, device=token_states.device)
        empty = torch.empty(0, dtype=torch.long, device=token_states.device)
        return keep, empty

    normalized = F.normalize(token_states.float(), p=2, dim=-1, eps=1e-12)
    distance = 1.0 - torch.mm(normalized, normalized.t())
    distance = distance.clamp_min(0.0)
    distance.fill_diagonal_(0.0)

    selected = []
    candidate_mask = torch.ones(num_tokens, dtype=torch.bool, device=token_states.device)

    for i in range(num_keep):
        if i == 0:
            # 원 DivPrune: 각 토큰의 nearest-neighbor distance가 가장 큰 토큰을 seed로 선택.
            scores = torch.topk(distance, 2, dim=0, largest=False).values[1, :]
        else:
            selected_idx = torch.tensor(selected, dtype=torch.long, device=token_states.device)
            scores = distance.index_select(0, selected_idx).min(dim=0).values

        scores = scores.masked_fill(~candidate_mask, float("-inf"))
        best_idx = int(scores.argmax().item())
        selected.append(best_idx)
        candidate_mask[best_idx] = False

    keep = torch.tensor(selected, dtype=torch.long, device=token_states.device)
    prune = torch.where(candidate_mask)[0]
    return keep, prune


def _normalize_selection_scores(scores: torch.Tensor) -> torch.Tensor:
    """Greedy token selection용 후보 점수를 [0, 1] 범위로 정규화한다."""
    scores = scores.float()
    score_min = scores.min()
    score_max = scores.max()
    denom = score_max - score_min
    if denom <= 1e-12:
        return torch.zeros_like(scores)
    return (scores - score_min) / denom


def cls_div_select(
    cls_scores: torch.Tensor,
    token_states: torch.Tensor,
    num_keep: int,
    alpha: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    단일 이미지의 patch token에 대해 CLS 중요도와 DivPrune 다양성을 함께 사용한다.

    첫 토큰은 CLS attention이 가장 큰 토큰으로 시작하고, 이후에는 후보별
    CLS score와 selected set까지의 min cosine distance를 결합한다.
    두 항은 후보 집합 내 min-max 정규화 후 결합하여 alpha가 스케일 차이에
    눌리지 않도록 한다.
    """
    if cls_scores.dim() != 1:
        raise ValueError(
            f"cls_scores must have shape (S,), got {tuple(cls_scores.shape)}"
        )
    if token_states.dim() != 2:
        raise ValueError(
            f"token_states must have shape (S, D), got {tuple(token_states.shape)}"
        )
    if cls_scores.shape[0] != token_states.shape[0]:
        raise ValueError(
            "cls_scores and token_states must have the same token count, got "
            f"{cls_scores.shape[0]} and {token_states.shape[0]}"
        )

    num_tokens = token_states.shape[0]
    num_keep = min(int(num_keep), num_tokens)

    if num_keep <= 0:
        empty = torch.empty(0, dtype=torch.long, device=token_states.device)
        return empty, torch.arange(num_tokens, dtype=torch.long, device=token_states.device)

    if num_tokens == 1:
        keep = torch.zeros(1, dtype=torch.long, device=token_states.device)
        empty = torch.empty(0, dtype=torch.long, device=token_states.device)
        return keep, empty

    normalized = F.normalize(token_states.float(), p=2, dim=-1, eps=1e-12)
    distance = 1.0 - torch.mm(normalized, normalized.t())
    distance = distance.clamp_min(0.0)
    distance.fill_diagonal_(0.0)

    selected = []
    candidate_mask = torch.ones(num_tokens, dtype=torch.bool, device=token_states.device)

    for i in range(num_keep):
        candidates = torch.where(candidate_mask)[0]
        cls_term = _normalize_selection_scores(cls_scores[candidates])

        if i == 0:
            combined_scores = cls_term
        else:
            selected_idx = torch.tensor(selected, dtype=torch.long, device=token_states.device)
            div_term = distance[candidates][:, selected_idx].min(dim=-1).values
            div_term = _normalize_selection_scores(div_term)
            combined_scores = alpha * cls_term + (1.0 - alpha) * div_term

        best_idx = int(candidates[combined_scores.argmax()].item())
        selected.append(best_idx)
        candidate_mask[best_idx] = False

    keep = torch.tensor(selected, dtype=torch.long, device=token_states.device)
    prune = torch.where(candidate_mask)[0]
    return keep, prune


def div_token_selection(
    token_states: torch.Tensor,
    num_keep: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    token_states: (B, S, D), CLS 포함
    return:       patch-local keep/prune indices, shapes (B, K), (B, S-1-K)
    """
    if token_states.dim() != 3:
        raise ValueError(
            f"token_states must have shape (B, S, D), got {tuple(token_states.shape)}"
        )

    patch_states = token_states[:, 1:, :]
    keep_indices = []
    prune_indices = []
    for batch_idx in range(patch_states.size(0)):
        keep, prune = div_select(
            token_states=patch_states[batch_idx],
            num_keep=num_keep,
        )
        keep_indices.append(keep)
        prune_indices.append(prune)

    return torch.stack(keep_indices, dim=0), torch.stack(prune_indices, dim=0)


def cls_div_token_selection(
    cls_scores: torch.Tensor,
    token_states: torch.Tensor,
    num_keep: int,
    alpha: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    cls_scores:   (B, S-1), token_states: (B, S, D), CLS 포함
    return:       patch-local keep/prune indices, shapes (B, K), (B, S-1-K)
    """
    if token_states.dim() != 3:
        raise ValueError(
            f"token_states must have shape (B, S, D), got {tuple(token_states.shape)}"
        )
    if cls_scores.dim() != 2:
        raise ValueError(
            f"cls_scores must have shape (B, S-1), got {tuple(cls_scores.shape)}"
        )

    patch_states = token_states[:, 1:, :]
    if cls_scores.shape[:2] != patch_states.shape[:2]:
        raise ValueError(
            "cls_scores and token_states patch dimensions must match, got "
            f"{tuple(cls_scores.shape)} and {tuple(patch_states.shape)}"
        )

    keep_indices = []
    prune_indices = []
    for batch_idx in range(patch_states.size(0)):
        keep, prune = cls_div_select(
            cls_scores=cls_scores[batch_idx],
            token_states=patch_states[batch_idx],
            num_keep=num_keep,
            alpha=alpha,
        )
        keep_indices.append(keep)
        prune_indices.append(prune)

    return torch.stack(keep_indices, dim=0), torch.stack(prune_indices, dim=0)


@torch.no_grad()
def identify_tokens(
    attn_weights: torch.Tensor,
    dominant_num: int,
    contextual_num: int,
    key_states: Optional[torch.Tensor] = None,
    token_states: Optional[torch.Tensor] = None,
    dominant_selection: str = "topk",
    mmr_alpha: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    식별 레이어의 attention으로 kept/pruned 토큰 마스크를 반환한다.

    Args:
        attn_weights:   (B, num_heads, seq_len, seq_len)
        dominant_num:   CLS attention top-k patch 토큰 수 (CLS 자신 미포함)
        contextual_num: remaining 중 uniform-step으로 확정할 context target 수
        key_states:     MMR 사용 시 (B, H, seq_len, D_head)
        token_states:   DivPrune 사용 시 식별 레이어 hidden states (B, seq_len, D)
        dominant_selection: "topk"이면 기존 top-k, "mmr"이면 MMR 선택,
                            "div"이면 DivPrune max-min diversity 선택,
                            "cls_div"이면 CLS + DivPrune 다양성 선택
        mmr_alpha:      MMR/CLS-Div에서 CLS 중요도 가중치

    Returns:
        kept_mask:  (B, seq_len) bool — True = CLS + dominant + contextual target
        prune_mask: (B, seq_len) bool — True = pruned (== ~kept_mask)

    Note:
        argmax 기반 연산이므로 @torch.no_grad() 블록 내에서만 호출한다.
        배치 내 이미지마다 dominant가 달라지지만 kept/prune 수는 고정이므로
        (B, seq_len) 마스크 형태로 배치 차원을 그대로 유지한다.
    """
    B, _, seq_len, _ = attn_weights.shape
    dominant_selection = dominant_selection.lower()
    if dominant_selection not in ("topk", "mmr", "div", "cls_div"):
        raise ValueError(
            f"dominant_selection must be 'topk', 'mmr', 'div', or 'cls_div', got {dominant_selection!r}"
        )

    # --- Dominant: CLS → patch attention top-k ---
    # CLS(행 0)가 각 patch(열 1..)에 주는 attention을 head 방향으로 합산
    cls_attn_sum = attn_weights[:, :, 0, 1:].sum(dim=1)            # (B, seq_len-1)
    if dominant_selection == "div":
        if token_states is None:
            raise ValueError("token_states must be provided when dominant_selection='div'")
        topk_idx, _ = div_token_selection(
            token_states,
            num_keep=dominant_num,
        )
        topk_idx = topk_idx + 1  # +1: CLS offset 보정
    elif dominant_selection == "cls_div":
        if token_states is None:
            raise ValueError("token_states must be provided when dominant_selection='cls_div'")
        topk_idx, _ = cls_div_token_selection(
            cls_attn_sum,
            token_states,
            num_keep=dominant_num,
            alpha=mmr_alpha,
        )
        topk_idx = topk_idx + 1  # +1: CLS offset 보정
    elif dominant_selection == "mmr":
        if key_states is None:
            raise ValueError("key_states must be provided when dominant_selection='mmr'")
        topk_idx, _ = mmr_token_selection(
            cls_attn_sum,
            key_states,
            num_keep=dominant_num,
            alpha=mmr_alpha,
        )
        topk_idx = topk_idx + 1  # +1: CLS offset 보정
    else:
        topk_idx = cls_attn_sum.topk(dominant_num, dim=1).indices + 1
    cls_col = torch.zeros(B, 1, dtype=topk_idx.dtype, device=topk_idx.device)
    dominant_indices = torch.cat([cls_col, topk_idx], dim=1)        # (B, dominant_num+1)

    # remaining_mask: True = dominant/CLS 가 아닌 나머지 토큰
    remaining_mask = torch.ones(B, seq_len, dtype=torch.bool, device=attn_weights.device)
    remaining_mask.scatter_(1, dominant_indices, 0)  # 0 == False: dominant 위치 제거

    # --- kept_mask: CLS + dominant + contextual target ---
    kept_mask = ~remaining_mask                          # True = CLS + dominant
    if contextual_num > 0:
        # --- Contextual: remaining 중 uniform step으로 target만 선택 ---
        # (원본 VisionZip의 target selection만 차용, merge/key-sim 단계 완전 제거)
        remaining_count = seq_len - (dominant_num + 1)   # 배치 전체에서 동일
        step = max(1, remaining_count // contextual_num)
        local_idx = torch.arange(
            0, remaining_count, step, device=attn_weights.device
        )[:contextual_num]  # (contextual_num,) — remaining 공간에서의 0-based 인덱스

        # nonzero()는 C-order(행 우선)로 True 위치를 반환하므로
        # 각 배치 행이 exactly remaining_count개의 True를 가지면 reshape 가능
        global_remaining = remaining_mask.nonzero()[:, 1].view(B, remaining_count)
        contextual_global = global_remaining[:, local_idx]  # (B, contextual_num)
        kept_mask.scatter_(1, contextual_global, 1)          # 1 == True: contextual 추가

    return kept_mask, ~kept_mask


def inject_bias(
    hidden_states: torch.Tensor,
    kept_mask: torch.Tensor,
    r: torch.Tensor,
    p: torch.Tensor,
    bias_mode: str = "both",
    patch_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    hidden_states의 kept/pruned 위치에 설정된 bias를 더한다.

    0 텐서를 만든 뒤 scatter_add로 r/p를 각 위치에 산란하고
    원본 hidden_states에 더하는 방식으로 r, p에 대한 gradient를 보장한다.

    Args:
        hidden_states: (B, S, D)
        kept_mask:     (B, S) bool — True = kept token
        r:             (D,) — kept 토큰용 bias 벡터
        p:             (D,) — pruned 토큰용 bias 벡터
        bias_mode:     "both", "prune_only", 또는 "none"
        patch_mask:    Optional (B, S) bool. 주어지면 True 위치에만 bias를 주입한다.

    Returns:
        (B, S, D) — hidden_states + delta
    """
    bias_mode = bias_mode.lower()
    if bias_mode not in ("both", "prune_only", "none"):
        raise ValueError(
            f"bias_mode must be 'both', 'prune_only', or 'none', got {bias_mode!r}"
        )
    if bias_mode == "none":
        return hidden_states

    B, S, D = hidden_states.shape
    if patch_mask is not None:
        if patch_mask.shape != kept_mask.shape:
            raise ValueError(
                f"patch_mask must have shape {tuple(kept_mask.shape)}, got {tuple(patch_mask.shape)}."
            )
        patch_mask = patch_mask.to(device=hidden_states.device, dtype=torch.bool)
        kept_mask = kept_mask.to(device=hidden_states.device, dtype=torch.bool) & patch_mask
        prune_mask = (~kept_mask.to(device=hidden_states.device, dtype=torch.bool)) & patch_mask
    else:
        kept_mask = kept_mask.to(device=hidden_states.device, dtype=torch.bool)
        prune_mask = ~kept_mask

    num_kept  = int(kept_mask[0].sum())   # identify_tokens 이후 배치 전체 동일
    num_prune = int(prune_mask[0].sum())

    # pruned 전역 인덱스: (B, num_prune)
    # nonzero()는 C-order(행 우선)로 반환 → 배치당 동일 개수이면 reshape 가능
    prune_pos = prune_mask.nonzero()[:, 1].view(B, num_prune)

    # D 차원으로 확장한 scatter index
    prune_idx = prune_pos.unsqueeze(-1).expand(-1, -1, D)  # (B, num_prune, D)

    # p를 토큰 수만큼 확장 (expand = view이므로 grad 연결 유지)
    p_src = p.unsqueeze(0).unsqueeze(0).expand(B, num_prune, -1)  # (B, num_prune, D)

    delta = torch.zeros_like(hidden_states)
    if num_prune > 0:
        delta = delta.scatter_add(1, prune_idx, p_src)
    if bias_mode == "both":
        if num_kept > 0:
            kept_pos = kept_mask.nonzero()[:, 1].view(B, num_kept)
            kept_idx = kept_pos.unsqueeze(-1).expand(-1, -1, D)        # (B, num_kept, D)
            r_src = r.unsqueeze(0).unsqueeze(0).expand(B, num_kept, -1)
            delta = delta.scatter_add(1, kept_idx, r_src)

    return hidden_states + delta
