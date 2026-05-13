# MoE LoRA: 설계 및 구현

AbsorbZip의 토큰 유형별 분리 LoRA 구현에 대한 설명. 코드 위치: `visionzip/vision_lora.py`.

---

## 1. 설계 배경

### Standard VisionZip의 한계

Standard VisionZip은 레이어 22에서 토큰을 식별하고 동시에 제거한다. pruned token이 이미 계산된 표현을 LLM에 전달되기 전에 사라지기 때문에, pruned token이 담고 있던 정보는 kept token으로 전달될 기회 없이 소실된다.

### AbsorbZip: 식별과 제거 분리

AbsorbZip은 식별 시점을 앞당겨 `identify_layer`(예: 12)에서 kept/pruned를 분류하되, 실제 제거는 `prune_layer`(22)까지 미룬다. 식별 이후 레이어에서 pruned token은 아직 sequence 안에 있으므로 kept token이 self-attention을 통해 pruned token의 정보를 자연스럽게 흡수할 수 있다.

### 단일 LoRA의 문제

`identify_layer` 이후 kept/pruned token의 학습 목적은 서로 반대 방향이다.

- **pruned token**: kept token이 absorb할 수 있도록 의미 정보를 표면에 드러내야 한다.
- **kept token**: pruned token으로부터 받아들인 정보를 집약해야 한다.

단일 shared LoRA는 두 목적으로부터 동시에 상충하는 gradient를 받기 때문에 어느 쪽도 잘 특화되지 못한다. 각 token 유형을 독립 branch로 분리하면 이 충돌이 해소된다.

---

## 2. 클래스 구조 (`visionzip/vision_lora.py`)

### AbsorbZipLoRALinear — 단일 branch

`router="single"` 사용 시 적용. frozen base `nn.Linear`에 단일 low-rank branch를 덧붙인다. 토큰 유형 구분 없이 모든 토큰에 동일 업데이트 적용.

```
forward(x):
    return base(x) + B(A(dropout(x))) * scaling
```

### AbsorbZipMoELoRALinear — 토큰 유형별 branch

`router="token_type"` 사용 시 적용. kept/pruned 각각 독립 파라미터 쌍을 가진다.

```
vision_lora_keep_A / vision_lora_keep_B   ← kept token 전용
vision_lora_prune_A / vision_lora_prune_B ← pruned token 전용
```

CLS token은 kept/pruned 어느 쪽에도 해당하지 않으므로 `route_mask[:, 0] = False`로 양쪽 branch 모두 제외되어 base projection만 통과한다.

`supports_absorbzip_token_routing = True` class attribute: `_projection_forward`가 이 flag를 보고 마스크 주입 경로를 선택한다.

**초기화**: A → Kaiming uniform, B → zeros. 학습 시작 시 전체 출력이 base와 동일하게 유지되는 no-op 보장.

**`enable_keep` / `enable_prune` flag**: 특정 projection에서 한쪽 branch만 활성화할 수 있다. 두 flag 모두 False이면 ValueError.

---

## 3. LoRA 부착 위치

### 레이어 범위

`apply_absorbzip_vision_lora` → `resolve_vision_lora_layers` (`visionzip/vision_lora.py:267`)

| `layer_scope` | 적용 레이어 인덱스 | 비고 |
|---|---|---|
| `"bias_layers"` (기본) | `identify_layer+1` ~ `prune_layer` (inclusive) | kept_mask가 이미 존재하는 구간. MoE routing이 의미있는 유일한 구간 |
| `"all"` | `0` ~ `prune_layer` (inclusive) | identify_layer 이전 구간은 kept_mask가 없으므로 routing 불가 — keep branch로 fallback |

CLIP ViT-L/14 기준 (`identify_layer=12`, `prune_layer=22`): `"bias_layers"` → **레이어 13–22** (10개 레이어)

### Projection 대상

각 대상 레이어의 `CLIPAttention` 내 아래 projection 중 설정에 따라 선택:

```
q_proj, k_proj, v_proj, out_proj
```

래핑 방식: 기존 `nn.Linear`를 `AbsorbZipMoELoRALinear`로 교체 (in-place `setattr`). base weight는 frozen 상태로 내부에 보존.

`router="token_type"`에서 keep_targets ≠ prune_targets인 경우 합집합(`_ordered_union_targets`)을 래핑하되, 각 projection의 `enable_keep` / `enable_prune`을 개별 설정한다.

---

## 4. 라우팅 메커니즘 (마스크 흐름)

마스크는 forward pass마다 레이어 루프에서 attribute로 주입되며, projection이 호출될 때 weakref로 읽힌다.

```
[clip_encoder.py] CLIPVisionTower_AbsorbZip.forward
│
├─ identify_layer 통과 후 identify_tokens() → kept_mask (B, S)
│
└─ 이후 각 레이어 i 처리 전:
     layer.self_attn._absorbzip_kept_mask      = kept_mask
     layer.self_attn._absorbzip_lora_route_mask = lora_route_mask  # [:, 0]=False (CLS 제외)
     layer.self_attn._absorbzip_prompt_mask     = prompt_mask       # optional

[utils.py] _projection_forward(module, hidden_states)
│
├─ module.supports_absorbzip_token_routing 확인
├─ module._absorbzip_parent_attn_ref()  →  parent CLIPAttention 참조
└─ 마스크 읽기 → module(x, token_mask=..., route_mask=..., ...) 호출

[vision_lora.py] AbsorbZipMoELoRALinear.forward
│
├─ keep_mask  = token_mask & route_mask     (kept token, CLS 제외)
├─ prune_mask = ~token_mask & route_mask    (pruned token, CLS 제외)
├─ keep_out   = _lora_keep(x)  * keep_mask.unsqueeze(-1)
├─ prune_out  = _lora_prune(x) * prune_mask.unsqueeze(-1)
└─ return base_out + (keep_out + prune_out) * scaling
```

`_absorbzip_force_base_projection=True`가 설정된 경우 LoRA를 완전히 bypass하고 `base_linear(x)`만 반환. Distillation teacher 계산 시 student와 같은 모델 가중치를 쓰면서 원본 frozen CLIP 표현을 얻기 위해 사용.

---

## 5. 파라미터 및 학습 설정

### 학습 가능 파라미터

base `nn.Linear`의 weight는 `requires_grad=False`. LoRA 파라미터만 trainable:

```
vision_lora_keep_A.weight
vision_lora_keep_B.weight
vision_lora_prune_A.weight
vision_lora_prune_B.weight
```

`mark_only_absorbzip_vision_lora_as_trainable(module)`: `"vision_lora_"` 포함 이름의 파라미터만 활성화. 학습 스크립트에서 전체 모델을 freeze한 뒤 이 함수로 LoRA만 열 때 사용.

`iter_absorbzip_vision_lora_parameters(module)`: LoRA 파라미터만 순회. optimizer 파라미터 그룹을 나눌 때 사용 (`vision_lora_lr`을 독립 학습률로 지정).

### 전체 학습 대상 구조

```
CLIP base weights    → frozen (requires_grad=False)
LLM weights          → frozen
vision_lora_*        → trainable, vision_lora_lr
bias_module (r/p)    → optional trainable, bias_module_lr
mm_projector         → trainable, mm_projector_lr
```

---

## 6. 설정 옵션

`visionzip_absorbzip()` (`visionzip/main.py`)에 전달하는 LoRA 관련 파라미터:

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `vision_lora_enable` | `False` | LoRA 부착 여부 |
| `vision_lora_r` | `8` | rank |
| `vision_lora_alpha` | `10` | scaling = alpha / r |
| `vision_lora_dropout` | `0.05` | input dropout |
| `vision_lora_targets` | `"qkv"` | 기본 projection 대상 (양쪽 branch 공통) |
| `vision_lora_keep_targets` | `None` | kept branch 전용 override (None → targets 사용) |
| `vision_lora_prune_targets` | `None` | pruned branch 전용 override (None → targets 사용) |
| `vision_lora_layer_scope` | `"bias_layers"` | `"bias_layers"` or `"all"` |
| `vision_lora_router` | `"single"` | `"single"` → 단일 branch, `"token_type"` → MoE |
| `vision_prompt_lora_route` | `"none"` | learnable prompt token이 사용할 branch (`"keep"` / `"prune"` / `"none"`) |

---

## 7. Asymmetric Target 설계 의도

`keep_targets ≠ prune_targets`로 구성할 경우 attention 내 역할 분담을 더 명시적으로 설계할 수 있다.

**kept token 관점**: 다른 token으로부터 어떤 정보를 수집할지(query), 수집한 정보를 최종 표현으로 어떻게 정리할지(output)가 핵심이다. → `q_proj`, `out_proj`가 중요.

**pruned token 관점**: kept token이 자신에게 attend할 때 어떤 정보를 노출할지(key), value로 어떤 내용을 전달할지(value)가 핵심이다. → `k_proj`, `v_proj`가 중요.

이 관점에서 `keep_targets="qvo"`, `prune_targets="kvo"` 구성은 다음과 같이 해석된다:

```
q_proj:   kept branch만 학습  → kept token이 더 잘 선별적으로 attend
k_proj:   pruned branch만 학습 → pruned token이 더 잘 노출
v_proj:   pruned branch만 학습 → pruned token이 전달할 내용을 정제
out_proj: 양쪽 branch 모두 학습 → attention 결과를 각 역할에 맞게 재구성
```

구현상으로는 합집합(`q, k, v, out`)이 모두 래핑되고, 각 `AbsorbZipMoELoRALinear` 인스턴스의 `enable_keep` / `enable_prune`이 개별 설정된다. 비활성화된 branch는 zero tensor를 반환하므로 불필요한 파라미터 업데이트가 없다.

---

## 8. Distillation Loss

학습 중 MoE LoRA가 원본 CLIP 표현에서 너무 멀어지는 것을 방지하기 위한 정규화. 두 종류가 독립적으로 구현되어 있으며 동시 사용 가능.

상세 설명 및 파라미터:
→ [`LLaVA/scripts/v1_5/absorbzip_train/pruning_moe_distill/distill-loss.md`](LLaVA/scripts/v1_5/absorbzip_train/pruning_moe_distill/distill-loss.md)
