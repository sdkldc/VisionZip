import torch
import torch.nn as nn

from .utils import inject_bias


class AbsorbZipBias(nn.Module):
    """
    num_layers개의 레이어 각각에 대해 kept 토큰용 r_bias,
    pruned 토큰용 p_bias 한 쌍을 관리한다.

    shape: (num_layers, hidden_dim) — 0으로 초기화.
    0 초기화: 학습 시작 시점에 bias=0이므로 forward가
    "merge 없이 dominant+context target만 남긴 상태"와 동일하게 동작하여
    안정적인 학습 궤적을 보장한다.
    """

    def __init__(self, num_layers: int, hidden_dim: int) -> None:
        super().__init__()
        self.r_bias = nn.Parameter(torch.zeros(num_layers, hidden_dim))
        self.p_bias = nn.Parameter(torch.zeros(num_layers, hidden_dim))

    def apply_bias(
        self,
        hidden_states: torch.Tensor,
        kept_mask: torch.Tensor,
        layer_idx: int,
        bias_mode: str = "both",
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, S, D)
            kept_mask:     (B, S) bool, True = kept token
            layer_idx:     0-based index into [identify_layer+1 … prune_layer]
        Returns:
            (B, S, D) — hidden_states + bias via inject_bias. "none"이면 그대로 반환.
        """
        return inject_bias(
            hidden_states,
            kept_mask,
            self.r_bias[layer_idx],
            self.p_bias[layer_idx],
            bias_mode=bias_mode,
        )
