import torch
import torch.nn as nn


class AbsorbZipPrompt(nn.Module):
    """
    Learnable visual prompt tokens inserted inside the CLIP vision encoder.

    The prompt is zero-initialized so enabling the module starts from the least
    disruptive state possible.
    """

    def __init__(self, num_prompts: int, hidden_dim: int) -> None:
        super().__init__()
        if num_prompts <= 0:
            raise ValueError(f"num_prompts must be positive, got {num_prompts}.")
        self.prompt = nn.Parameter(torch.zeros(num_prompts, hidden_dim))

    def get_prompt(self, batch_size: int) -> torch.Tensor:
        return self.prompt.unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, batch_size: int) -> torch.Tensor:
        return self.get_prompt(batch_size)
