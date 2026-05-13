import re
import weakref
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn


TARGET_ALIASES = {
    "q": "q_proj",
    "query": "q_proj",
    "q_proj": "q_proj",
    "k": "k_proj",
    "key": "k_proj",
    "k_proj": "k_proj",
    "v": "v_proj",
    "value": "v_proj",
    "v_proj": "v_proj",
    "o": "out_proj",
    "out": "out_proj",
    "out_proj": "out_proj",
}
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")


class AbsorbZipLoRALinear(nn.Module):
    """
    LoRA adapter for CLIP attention projections.

    The wrapped base Linear is kept frozen. The low-rank branch follows the
    same initialization convention used by common PEFT LoRA implementations:
    A is Kaiming-initialized, B starts at zero, so insertion is initially a
    no-op.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 10,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}.")

        self.base_linear = base_linear
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.vision_lora_dropout = nn.Dropout(p=float(lora_dropout))
        self.vision_lora_A = nn.Linear(base_linear.in_features, r, bias=False)
        self.vision_lora_B = nn.Linear(r, base_linear.out_features, bias=False)

        nn.init.kaiming_uniform_(self.vision_lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.vision_lora_B.weight)

        for param in self.base_linear.parameters():
            param.requires_grad_(False)

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.vision_lora_A.to(device=device, dtype=dtype)
        self.vision_lora_B.to(device=device, dtype=dtype)

    @property
    def weight(self):
        return self.base_linear.weight

    @property
    def bias(self):
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_absorbzip_force_base_projection", False):
            return self.base_linear(x)
        base_out = self.base_linear(x)
        lora_out = self.vision_lora_B(
            self.vision_lora_A(self.vision_lora_dropout(x))
        )
        return base_out + lora_out * self.scaling


class AbsorbZipMoELoRALinear(nn.Module):
    """
    Token-type routed LoRA adapter for CLIP attention projections.

    Kept and pruned patch tokens use separate LoRA branches. Tokens outside the
    route mask, e.g. CLS, receive only the frozen base projection.
    """

    supports_absorbzip_token_routing = True

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        lora_alpha: int = 10,
        lora_dropout: float = 0.05,
        enable_keep: bool = True,
        enable_prune: bool = True,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}.")
        if not enable_keep and not enable_prune:
            raise ValueError("At least one token-type LoRA branch must be enabled.")

        self.base_linear = base_linear
        self.router = "token_type"
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.enable_keep = bool(enable_keep)
        self.enable_prune = bool(enable_prune)
        self.vision_lora_dropout = nn.Dropout(p=float(lora_dropout))
        if self.enable_keep:
            self.vision_lora_keep_A = nn.Linear(base_linear.in_features, r, bias=False)
            self.vision_lora_keep_B = nn.Linear(r, base_linear.out_features, bias=False)
            nn.init.kaiming_uniform_(self.vision_lora_keep_A.weight, a=5**0.5)
            nn.init.zeros_(self.vision_lora_keep_B.weight)
        else:
            self.vision_lora_keep_A = None
            self.vision_lora_keep_B = None
        if self.enable_prune:
            self.vision_lora_prune_A = nn.Linear(base_linear.in_features, r, bias=False)
            self.vision_lora_prune_B = nn.Linear(r, base_linear.out_features, bias=False)
            nn.init.kaiming_uniform_(self.vision_lora_prune_A.weight, a=5**0.5)
            nn.init.zeros_(self.vision_lora_prune_B.weight)
        else:
            self.vision_lora_prune_A = None
            self.vision_lora_prune_B = None

        for param in self.base_linear.parameters():
            param.requires_grad_(False)

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        if self.enable_keep:
            self.vision_lora_keep_A.to(device=device, dtype=dtype)
            self.vision_lora_keep_B.to(device=device, dtype=dtype)
        if self.enable_prune:
            self.vision_lora_prune_A.to(device=device, dtype=dtype)
            self.vision_lora_prune_B.to(device=device, dtype=dtype)

    @property
    def weight(self):
        return self.base_linear.weight

    @property
    def bias(self):
        return self.base_linear.bias

    def _zero_lora(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros((*x.shape[:-1], self.base_linear.out_features))

    def _lora_keep(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enable_keep:
            return self._zero_lora(x)
        return self.vision_lora_keep_B(
            self.vision_lora_keep_A(self.vision_lora_dropout(x))
        )

    def _lora_prune(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enable_prune:
            return self._zero_lora(x)
        return self.vision_lora_prune_B(
            self.vision_lora_prune_A(self.vision_lora_dropout(x))
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        route_mask: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        prompt_lora_route: str = "none",
    ) -> torch.Tensor:
        if getattr(self, "_absorbzip_force_base_projection", False):
            return self.base_linear(x)
        base_out = self.base_linear(x)
        prompt_lora_route = (prompt_lora_route or "none").lower()
        if prompt_lora_route not in ("keep", "prune", "none"):
            raise ValueError(
                "prompt_lora_route must be 'keep', 'prune', or 'none', "
                f"got {prompt_lora_route!r}."
            )

        if token_mask is None:
            lora_out = self._lora_keep(x)
            if route_mask is not None:
                lora_out = lora_out * route_mask.to(
                    device=x.device,
                    dtype=torch.bool,
                ).unsqueeze(-1).to(dtype=lora_out.dtype)
            return base_out + lora_out * self.scaling

        if token_mask.shape != x.shape[:2]:
            raise ValueError(
                f"token_mask must have shape {tuple(x.shape[:2])}, got {tuple(token_mask.shape)}."
            )
        if route_mask is not None and route_mask.shape != x.shape[:2]:
            raise ValueError(
                f"route_mask must have shape {tuple(x.shape[:2])}, got {tuple(route_mask.shape)}."
            )
        if prompt_mask is not None and prompt_mask.shape != x.shape[:2]:
            raise ValueError(
                f"prompt_mask must have shape {tuple(x.shape[:2])}, got {tuple(prompt_mask.shape)}."
            )

        keep_mask = token_mask.to(device=x.device, dtype=torch.bool)
        if route_mask is not None:
            active_mask = route_mask.to(device=x.device, dtype=torch.bool)
            keep_mask = keep_mask & active_mask
        else:
            active_mask = torch.ones_like(keep_mask, dtype=torch.bool, device=x.device)
        prune_mask = (~token_mask.to(device=x.device, dtype=torch.bool)) & active_mask
        if prompt_mask is not None:
            prompt_mask = prompt_mask.to(device=x.device, dtype=torch.bool)
            if prompt_lora_route == "keep":
                keep_mask = (keep_mask | prompt_mask) & active_mask
                prune_mask = prune_mask & (~prompt_mask)
            elif prompt_lora_route == "prune":
                prune_mask = (prune_mask | prompt_mask) & active_mask
                keep_mask = keep_mask & (~prompt_mask)
            else:
                keep_mask = keep_mask & (~prompt_mask)
                prune_mask = prune_mask & (~prompt_mask)

        keep_out = self._lora_keep(x) * keep_mask.unsqueeze(-1).to(dtype=base_out.dtype)
        prune_out = self._lora_prune(x) * prune_mask.unsqueeze(-1).to(dtype=base_out.dtype)
        lora_out = keep_out + prune_out
        return base_out + lora_out * self.scaling


def parse_vision_lora_targets(targets: str | Sequence[str]) -> List[str]:
    if isinstance(targets, str):
        normalized = targets.strip().lower()
        if normalized in {"all", "attn", "qkvo", "qkov", "qkvout"}:
            raw_targets = list(ATTN_TARGETS)
        elif normalized == "qkv":
            raw_targets = ["q", "k", "v"]
        elif re.search(r"[, +/]", normalized):
            raw_targets = [part for part in re.split(r"[, +/]+", normalized) if part]
        else:
            raw_targets = list(normalized) if set(normalized) <= {"q", "k", "v", "o"} else [normalized]
    else:
        raw_targets = list(targets)

    parsed: List[str] = []
    for target in raw_targets:
        key = str(target).strip().lower()
        if key not in TARGET_ALIASES:
            valid = ", ".join(sorted(TARGET_ALIASES))
            raise ValueError(f"Unknown vision LoRA target '{target}'. Valid targets: {valid}.")
        module_name = TARGET_ALIASES[key]
        if module_name not in parsed:
            parsed.append(module_name)
    return parsed


def _ordered_union_targets(*target_lists: Sequence[str]) -> List[str]:
    present = {target for target_list in target_lists for target in target_list}
    return [target for target in ATTN_TARGETS if target in present]


def resolve_vision_lora_layers(
    num_layers: int,
    prune_layer: int,
    identify_layer: int,
    layer_scope: str,
) -> List[int]:
    scope = layer_scope.strip().lower()
    if scope in {"bias", "bias_layers", "after_identify", "default"}:
        start = identify_layer + 1
        end = prune_layer
    elif scope in {"all", "all_layers", "encoder"}:
        start = 0
        end = prune_layer
    else:
        raise ValueError(
            "absorbzip_vision_lora_layer_scope must be one of "
            "'bias_layers' or 'all', got "
            f"'{layer_scope}'."
        )

    if start < 0 or end >= num_layers or start > end:
        raise ValueError(
            f"Invalid vision LoRA layer range [{start}, {end}] for "
            f"num_layers={num_layers}, identify_layer={identify_layer}, prune_layer={prune_layer}."
        )
    return list(range(start, end + 1))


def apply_absorbzip_vision_lora(
    vision_model: nn.Module,
    identify_layer: int,
    layer_scope: str = "bias_layers",
    targets: str | Sequence[str] = "qkv",
    keep_targets: str | Sequence[str] | None = None,
    prune_targets: str | Sequence[str] | None = None,
    r: int = 8,
    alpha: int = 10,
    dropout: float = 0.05,
    router: str = "single",
) -> List[str]:
    router = router.strip().lower()
    if router not in ("single", "token_type"):
        raise ValueError(
            "absorbzip_vision_lora_router must be 'single' or 'token_type', "
            f"got {router!r}."
        )

    layers = vision_model.vision_model.encoder.layers
    prune_layer = len(layers) - 2
    base_targets = parse_vision_lora_targets(targets)
    if router == "token_type":
        keep_modules = parse_vision_lora_targets(keep_targets) if keep_targets else base_targets
        prune_modules = parse_vision_lora_targets(prune_targets) if prune_targets else base_targets
        target_modules = _ordered_union_targets(keep_modules, prune_modules)
    else:
        if keep_targets or prune_targets:
            raise ValueError(
                "absorbzip_vision_lora_keep_targets/prune_targets require "
                "absorbzip_vision_lora_router='token_type'."
            )
        keep_modules = base_targets
        prune_modules = base_targets
        target_modules = base_targets
    layer_indices = resolve_vision_lora_layers(
        num_layers=len(layers),
        prune_layer=prune_layer,
        identify_layer=identify_layer,
        layer_scope=layer_scope,
    )

    wrapped_names: List[str] = []
    for layer_idx in layer_indices:
        self_attn = layers[layer_idx].self_attn
        for target_name in target_modules:
            current = getattr(self_attn, target_name)
            if isinstance(current, (AbsorbZipLoRALinear, AbsorbZipMoELoRALinear)):
                base_linear = current.base_linear
            else:
                base_linear = current
            if not isinstance(base_linear, nn.Linear):
                raise TypeError(
                    f"Expected CLIP attention projection '{target_name}' at layer {layer_idx} "
                    f"to be nn.Linear, got {type(base_linear).__name__}."
                )
            wrapper_cls = AbsorbZipMoELoRALinear if router == "token_type" else AbsorbZipLoRALinear
            if router == "token_type":
                wrapped = wrapper_cls(
                    base_linear,
                    r=r,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    enable_keep=target_name in keep_modules,
                    enable_prune=target_name in prune_modules,
                )
            else:
                wrapped = wrapper_cls(
                    base_linear,
                    r=r,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                )
            if router == "token_type":
                wrapped._absorbzip_parent_attn_ref = weakref.ref(self_attn)
            setattr(self_attn, target_name, wrapped)
            wrapped_names.append(f"vision_model.encoder.layers.{layer_idx}.self_attn.{target_name}")
    return wrapped_names


def mark_only_absorbzip_vision_lora_as_trainable(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "vision_lora_" in name:
            param.requires_grad_(True)


def iter_absorbzip_vision_lora_parameters(module: nn.Module) -> Iterable[nn.Parameter]:
    for name, param in module.named_parameters():
        if "vision_lora_" in name:
            yield param
