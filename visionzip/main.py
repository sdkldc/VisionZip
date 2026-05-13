from .utils import CLIP_EncoderLayer_forward, CLIPAttention_forward, apply_info, apply_info_absorbzip
from .clip_encoder import CLIPVisionTower_VisionZip, CLIPVisionTower_AbsorbZip
from .llava_arch import (
    prepare_inputs_labels_for_multimodal_visionzip,
    prepare_inputs_labels_for_multimodal_absorbzip,
    encode_images_visionzip,
    encode_images_visionzip_multi,
    encode_images_absorbzip,
    restore_image_features_sorted,
)


def visionzip_absorbzip(
    model,
    dominant=54,
    contextual=10,
    identify_layer=12,
    vision_lora_enable=False,
    vision_lora_r=8,
    vision_lora_alpha=10,
    vision_lora_dropout=0.05,
    vision_lora_targets="qkv",
    vision_lora_keep_targets=None,
    vision_lora_prune_targets=None,
    vision_lora_layer_scope="bias_layers",
    vision_lora_router="single",
    vision_prompt_enable=False,
    vision_prompt_num=4,
    vision_prompt_pass_to_llm=False,
    vision_prompt_lora_route="none",
    dominant_selection="topk",
    mmr_alpha=0.7,
    bias_mode="both",
):
    """
    AbsorbZip 적용 엔트리포인트.

    Args:
        model:          LLaVA 모델 (LlavaLlamaForCausalLM 등)
        dominant:       CLS attention top-k dominant 토큰 수
        contextual:     uniform-step contextual target 토큰 수
        identify_layer: kept/pruned 분류에 사용할 CLIP encoder 레이어 인덱스
                        (0-based; 기본값 12, CLIP ViT-L/14 prune_layer=22)
        vision_lora_enable: CLIP attention projection에 LoRA를 부착할지 여부
        vision_lora_*:      비전 인코더 LoRA 설정. 기본 위치는 bias 주입 레이어와 동일
        vision_lora_router: "single"이면 기존 단일 LoRA, "token_type"이면
                            kept/pruned 토큰별 별도 LoRA branch 사용
        vision_lora_keep_targets/prune_targets:
                            token_type router에서 kept/remain 토큰 branch와
                            pruned 토큰 branch가 LoRA를 붙일 projection set.
                            None이면 기존 vision_lora_targets를 양쪽에 사용
        vision_prompt_enable: identify_layer 이후 learnable visual prompt 삽입 여부
        vision_prompt_num:    삽입할 prompt token 수
        vision_prompt_pass_to_llm:
                            True면 최종 projector 입력에 prompt도 포함
        vision_prompt_lora_route:
                            token_type LoRA에서 prompt가 사용할 branch.
                            "keep", "prune", "none" 중 하나
        dominant_selection: "topk"면 기존 CLS top-k, "mmr"이면 key 유사도 기반 MMR,
                            "div"이면 hidden state cosine distance 기반 DivPrune 선택,
                            "cls_div"이면 CLS 중요도와 DivPrune 다양성 결합
        mmr_alpha:          MMR/CLS-Div에서 CLS attention 중요도 가중치
        bias_mode:          "both"면 retain/pruned 모두, "prune_only"면 pruned에만,
                            "none"이면 bias를 주입하지 않음
    """
    from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPAttention
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
    from llava.model.llava_arch import LlavaMetaForCausalLM
    from .learnable_bias import AbsorbZipBias
    from .learnable_prompt import AbsorbZipPrompt
    from .vision_lora import apply_absorbzip_vision_lora

    vision_tower_wrapper = model.model.vision_tower          # CLIPVisionTower (LLaVA 래퍼)
    vision_model         = vision_tower_wrapper.vision_tower  # CLIPVisionModel
    dominant_selection = (dominant_selection or "topk").lower()
    bias_mode = (bias_mode or "both").lower()
    vision_lora_targets = vision_lora_targets or "qkv"
    vision_lora_keep_targets = vision_lora_keep_targets or None
    vision_lora_prune_targets = vision_lora_prune_targets or None
    vision_lora_layer_scope = vision_lora_layer_scope or "bias_layers"
    vision_lora_router = (vision_lora_router or "single").lower()
    vision_prompt_enable = bool(vision_prompt_enable)
    vision_prompt_num = int(vision_prompt_num)
    vision_prompt_pass_to_llm = bool(vision_prompt_pass_to_llm)
    vision_prompt_lora_route = (vision_prompt_lora_route or "none").lower()

    # 1. AbsorbZip 설정 검증
    num_clip_layers = len(vision_model.vision_model.encoder.layers)
    prune_layer     = num_clip_layers - 2          # 22 (ViT-L/14 기준)
    num_bias_layers = prune_layer - identify_layer  # bias 주입 레이어 수
    hidden_dim      = vision_model.config.hidden_size  # 1024
    num_patches     = vision_model.config.image_size // vision_model.config.patch_size
    num_patches     = num_patches * num_patches

    if identify_layer < 0 or identify_layer >= prune_layer:
        raise ValueError(
            f"identify_layer must be in [0, {prune_layer - 1}] so that at least "
            f"one later layer can receive bias, got {identify_layer}."
        )
    if dominant < 0 or contextual < 0:
        raise ValueError(
            f"dominant and contextual must be >= 0, got "
            f"dominant={dominant}, contextual={contextual}."
        )
    if dominant + contextual <= 0:
        raise ValueError(
            f"dominant + contextual must be > 0, got {dominant + contextual}."
        )
    if dominant + contextual > num_patches:
        raise ValueError(
            f"dominant + contextual must be <= number of patch tokens "
            f"({num_patches}), got {dominant + contextual}."
        )
    if dominant_selection not in ("topk", "mmr", "div", "cls_div"):
        raise ValueError(
            f"dominant_selection must be 'topk', 'mmr', 'div', or 'cls_div', got {dominant_selection!r}."
        )
    if not 0.0 <= mmr_alpha <= 1.0:
        raise ValueError(f"mmr_alpha must be in [0, 1], got {mmr_alpha}.")
    if bias_mode not in ("both", "prune_only", "none"):
        raise ValueError(
            f"bias_mode must be 'both', 'prune_only', or 'none', got {bias_mode!r}."
        )
    if vision_lora_router not in ("single", "token_type"):
        raise ValueError(
            "vision_lora_router must be 'single' or 'token_type', "
            f"got {vision_lora_router!r}."
        )
    if vision_prompt_num <= 0:
        raise ValueError(f"vision_prompt_num must be positive, got {vision_prompt_num}.")
    if vision_prompt_lora_route not in ("keep", "prune", "none"):
        raise ValueError(
            "vision_prompt_lora_route must be 'keep', 'prune', or 'none', "
            f"got {vision_prompt_lora_route!r}."
        )

    # 2. _info 설정
    apply_info_absorbzip(
        vision_model,
        dominant_num=dominant,
        contextual_num=contextual,
        identify_layer=identify_layer,
        dominant_selection=dominant_selection,
        mmr_alpha=mmr_alpha,
        bias_mode=bias_mode,
        vision_prompt_enable=vision_prompt_enable,
        vision_prompt_num=vision_prompt_num,
        vision_prompt_pass_to_llm=vision_prompt_pass_to_llm,
        vision_prompt_lora_route=vision_prompt_lora_route,
    )

    # 3. CLIPEncoderLayer / CLIPAttention 패치 (VisionZip과 공유)
    CLIPEncoderLayer.forward = CLIP_EncoderLayer_forward
    CLIPAttention.forward    = CLIPAttention_forward

    # 4. CLIP 원본 파라미터 frozen
    #    bias_module 등록 전에 수행해야 bias_module.parameters()는 영향받지 않음
    for param in vision_model.parameters():
        param.requires_grad_(False)

    # 5. AbsorbZipBias 생성 및 CLIPVisionTower attribute 로 등록
    #    nn.Module.__setattr__ 가 nn.Module 인스턴스를 서브모듈로 자동 등록 →
    #    vision_tower_wrapper.named_parameters() 와 state_dict() 에 포함됨

    vision_param = next(vision_model.parameters())
    bias_module = AbsorbZipBias(num_layers=num_bias_layers, hidden_dim=hidden_dim).to(
        device=vision_param.device,
        dtype=vision_param.dtype,
    )
    if bias_mode == "prune_only":
        bias_module.r_bias.requires_grad_(False)
    elif bias_mode == "none":
        bias_module.requires_grad_(False)
    vision_tower_wrapper.bias_module = bias_module  # submodule 자동 등록

    # 5-1. Optional CLIP vision LoRA.
    #      base CLIP weights stay frozen; only vision_lora_A/B are trainable when
    #      the training script explicitly opens them.
    if vision_lora_enable:
        wrapped_names = apply_absorbzip_vision_lora(
            vision_model,
            identify_layer=identify_layer,
            layer_scope=vision_lora_layer_scope,
            targets=vision_lora_targets,
            keep_targets=vision_lora_keep_targets,
            prune_targets=vision_lora_prune_targets,
            r=vision_lora_r,
            alpha=vision_lora_alpha,
            dropout=vision_lora_dropout,
            router=vision_lora_router,
        )
        vision_model._info["vision_lora_layers"] = wrapped_names
        vision_model._info["vision_lora_enable"] = True
        vision_model._info["vision_lora_targets"] = vision_lora_targets
        vision_model._info["vision_lora_keep_targets"] = vision_lora_keep_targets
        vision_model._info["vision_lora_prune_targets"] = vision_lora_prune_targets
        vision_model._info["vision_lora_layer_scope"] = vision_lora_layer_scope
        vision_model._info["vision_lora_router"] = vision_lora_router
    else:
        vision_model._info["vision_lora_enable"] = False

    # 5-2. Optional visual prompt tokens inserted only after token identification.
    if vision_prompt_enable:
        prompt_module = AbsorbZipPrompt(
            num_prompts=vision_prompt_num,
            hidden_dim=hidden_dim,
        ).to(device=vision_param.device, dtype=vision_param.dtype)
        vision_tower_wrapper.prompt_module = prompt_module

    # 6. CLIPVisionTower.forward 교체
    CLIPVisionTower.forward = CLIPVisionTower_AbsorbZip.forward

    # 7. LlavaMetaForCausalLM 메서드 교체
    if hasattr(LlavaMetaForCausalLM, 'prepare_inputs_labels_for_multimodal'):
        LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = \
            prepare_inputs_labels_for_multimodal_absorbzip
        LlavaMetaForCausalLM.encode_images_absorbzip = encode_images_absorbzip

    return model


def visionzip(model, dominant=191, contextual=30):

    apply_info(model.model.vision_tower.vision_tower, dominant_num=dominant-1, contextual_num=contextual)


    from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPAttention

    # 허깅페이스 구현을 VisionZip에 맞게 수정
    CLIPEncoderLayer.forward = CLIP_EncoderLayer_forward
    CLIPAttention.forward = CLIPAttention_forward

    # CLIPVisionTower의 forward 함수를 VisionZip에 맞게 수정
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
    CLIPVisionTower.forward = CLIPVisionTower_VisionZip.forward

    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower

    from llava.model.llava_arch import LlavaMetaForCausalLM

    # 구현한 함수들을 LlavaMetaForCausalLM 클래스에 추가
    # LLaVA의 기존 구현을 VisionZip에 맞게 수정
    if hasattr(LlavaMetaForCausalLM, 'prepare_inputs_labels_for_multimodal'):
        LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = prepare_inputs_labels_for_multimodal_visionzip
        LlavaMetaForCausalLM.restore_image_features_sorted = restore_image_features_sorted
        LlavaMetaForCausalLM.encode_images_visionzip_multi = encode_images_visionzip_multi
        LlavaMetaForCausalLM.encode_images_visionzip = encode_images_visionzip


    return model
