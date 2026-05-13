# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VisionZip is a visual token compression method for Vision-Language Models (VLMs). It reduces visual tokens fed to the LLM by selecting **dominant tokens** (high CLS-attention patches) and **contextual tokens** (uniformly-sampled remaining patches). The current active work is **AbsorbZip with MoE LoRA** — a trainable extension where CLIP attention projections carry separate LoRA branches per token type (kept vs. pruned), enabling token-type-aware differentiated learning.

Paper: [VisionZip: Longer is Better but Not Necessary in Vision Language Models](https://arxiv.org/abs/2412.04467) (CVPR 2025)

---

## Core Design: AbsorbZip + MoE LoRA

### Design Rationale

#### Problem with standard VisionZip

Standard VisionZip identifies and discards pruned tokens at the same layer (`prune_layer` = layer 22). The pruned tokens are dropped **before they can transfer any semantic content to the kept tokens**. Whatever information existed only in pruned tokens is permanently lost before the LLM ever sees the output.

#### Why identify early? (AbsorbZip)

AbsorbZip moves the identification decision to an earlier `identify_layer` (e.g., layer 12). After identification the pruned tokens are **not yet discarded** — they continue to participate in self-attention for the remaining `prune_layer − identify_layer` layers. During this window, kept tokens can attend to pruned tokens and absorb their information through the normal attention mechanism. By the time pruning actually executes at `prune_layer`, the kept tokens ideally already carry the relevant content from the pruned ones.

#### Why separate LoRA branches? (MoE LoRA)

After `identify_layer`, kept and pruned tokens have **opposing learning objectives**:

- **Pruned tokens** need to surface and expose their semantic content so kept tokens can absorb it.
- **Kept tokens** need to aggregate and incorporate the information arriving from pruned tokens.

A single shared LoRA adapter receives conflicting gradients from both objectives simultaneously, limiting specialization. By routing each token to a dedicated branch (`keep_branch` / `prune_branch`), the two objectives are fully decoupled. The CLS token is excluded from both branches via `route_mask` since it does not participate in this kept/pruned dynamic.

#### Role of learnable bias

The learnable bias (`r_bias` for kept, `p_bias` for pruned) is an **optional supplement**, not a requirement. MoE LoRA alone already differentiates token types through routing. The bias provides an additional explicit signal injected directly into hidden states so that the frozen CLIP attention layers (which cannot be updated) also receive a hint about each token's fate. Whether bias adds meaningful gain on top of MoE LoRA is an empirical question; it can be disabled with `bias_mode="none"`.

#### Summary

```
Standard VisionZip:  identify + prune at layer 22  → pruned token info is lost

AbsorbZip:           identify at layer 12           → intermediate layers for absorption
                     prune    at layer 22

MoE LoRA:            prune_branch  →  pruned tokens learn to surface content
                     keep_branch   →  kept tokens learn to absorb it

Learnable bias:      optional signal to frozen attention layers (bias_mode="none" to skip)
```

### Three-Phase Forward Pass (`visionzip/clip_encoder.py: CLIPVisionTower_AbsorbZip.forward`)

```
Layers 0 … identify_layer     → standard CLIP attention (no bias, no LoRA routing)
                               → at identify_layer: identify_tokens() classifies every
                                 patch as "kept" or "pruned" → kept_mask (B, S)

Layers identify_layer+1 … prune_layer (=num_layers-2=22 for ViT-L/14)
                               → inject_bias() adds (r_bias or p_bias) per token type
                               → MoE LoRA routes each token to keep_branch or prune_branch
                                 in q/k/v/out projections

After prune_layer              → discard pruned tokens; output kept patch tokens only
```

### Token Identification (`visionzip/utils.py: identify_tokens`)

Called once at `identify_layer`. Returns `kept_mask (B, S)` used for all subsequent layers.

| `dominant_selection` | Mechanism |
|---|---|
| `topk` | CLS row attention → top-k patch indices |
| `mmr` | CLS attention score + key-state similarity → Maximal Marginal Relevance |
| `div` | Hidden-state cosine distance → max-min diversity (DivPrune) |
| `cls_div` | Combines CLS importance (`alpha`) + DivPrune diversity (`1-alpha`) |

`contextual` tokens are added from the remaining set via uniform step sampling.

### MoE LoRA (`visionzip/vision_lora.py`)

Token-type routed LoRA 구현. 설계 배경·클래스 구조·부착 위치·라우팅 메커니즘·설정 옵션 전체는 **[`MoE-LoRA.md`](MoE-LoRA.md)** 참조.

핵심 요약:
- `AbsorbZipMoELoRALinear`: kept/pruned token 각각 독립 branch (`keep_A/B`, `prune_A/B`)
- 부착 레이어: `identify_layer+1` ~ `prune_layer` (ViT-L/14 기준 레이어 13–22, 10개)
- 부착 대상: `q_proj / k_proj / v_proj / out_proj` 중 설정한 projection
- CLS token은 `route_mask[:, 0]=False`로 양쪽 branch 모두 제외
- `router="single"` 사용 시 `AbsorbZipLoRALinear` (단일 branch) 로 대체

### Learnable Bias (`visionzip/learnable_bias.py: AbsorbZipBias`)

Holds `r_bias[num_bias_layers, hidden_dim]` and `p_bias[num_bias_layers, hidden_dim]` (zero-initialized). Injected via `inject_bias()` before each layer in the bias range. Controls how much the encoder "sees" the difference between kept and pruned tokens.

`bias_mode`: `"both"` (default), `"prune_only"`, or `"none"`.

### Learnable Prompt (`visionzip/learnable_prompt.py: AbsorbZipPrompt`)

Optional prompt tokens inserted after `identify_layer`. Controlled by `vision_prompt_enable`, `vision_prompt_num`, `vision_prompt_pass_to_llm`, `vision_prompt_lora_route`.

---

## Parameter Relationships (CLIP ViT-L/14 / LLaVA-1.5)

| Variable | Value | Derivation |
|---|---|---|
| Total patch tokens | 576 | 24×24 |
| `prune_layer` | 22 | `num_layers(24) - 2` |
| `num_bias_layers` | `prune_layer - identify_layer` | e.g. 10 when `identify_layer=12` |
| Valid `identify_layer` | `[0, 21]` | Must leave at least one bias layer |
| Default token budget | 64 | `dominant=54, contextual=10` |

---

## Entry Points

**Apply VisionZip (training-free):**
```python
from visionzip import visionzip
model = visionzip(model, dominant=54, contextual=10)
```

**Apply AbsorbZip with MoE LoRA:**
```python
from visionzip import visionzip_absorbzip
model = visionzip_absorbzip(
    model,
    dominant=54, contextual=10, identify_layer=12,
    vision_lora_enable=True,
    vision_lora_router="token_type",       # MoE routing
    vision_lora_keep_targets="qkv",
    vision_lora_prune_targets="qkv",
    vision_lora_layer_scope="bias_layers", # only layers after identify_layer
    bias_mode="both",
    dominant_selection="cls_div",          # best-performing selection strategy
    mmr_alpha=0.7,
)
```

---

## Distillation Loss (AbsorbZip Training)

AbsorbZip MoE LoRA 학습에는 두 가지 독립적인 distillation loss가 구현되어 있다.

- **Patch Mean MSE** (`distill_lambda` / `distill_space`): frozen CLIP의 patch 토큰 평균과 student의 patch 토큰 평균 간 MSE 손실
- **CLS Cosine** (`cls_distill_lambda` / `cls_distill_space`): frozen CLIP의 CLS 토큰과 student의 CLS 토큰 간 cosine 유사도 손실

상세 설명, 파라미터, 스크립트 목록, 구현 위치는 다음 파일을 참조:

**[`LLaVA/scripts/v1_5/absorbzip_train/pruning_moe_distill/distill-loss.md`](LLaVA/scripts/v1_5/absorbzip_train/pruning_moe_distill/distill-loss.md)**

---

## Repository Layout Notes

- `LLaVA/`, `lmms-eval/`, `divprune/` are gitignored local nested repos, managed separately.
- The `visionzip` package monkey-patches LLaVA internals at runtime — it does not subclass them. All patches happen in `visionzip_absorbzip()` / `visionzip()` inside `visionzip/main.py`.
- Evaluation follows lmms-eval conventions; add the two-line `visionzip_absorbzip(model, ...)` call after model load.
