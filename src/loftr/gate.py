# src/loftr/gate.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerGate(nn.Module):
    """
    轻量 gate 头：
        输入:  layer_desc  [B, L, D]  （D 一般是 2 * d_model）
        输出:  logits      [B, L]     （每个 cross 层一个 logit）

    后面在 Lightning 里用 softmax(logits, dim=-1) 得到每层的 exit 概率。
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert num_layers >= 1, "num_layers must be >= 1"

        layers = []
        dim = in_dim

        # 前 num_layers - 1 层: Linear + GELU (+ Dropout)
        for i in range(num_layers - 1):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim = hidden_dim

        # 最后一层: 输出 1 维 logit
        layers.append(nn.Linear(dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, layer_desc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            layer_desc: [B, L, D]

        Returns:
            logits: [B, L]  （每个样本、每个 cross 层一个标量打分）
        """
        B, L, D = layer_desc.shape
        x = layer_desc.reshape(B * L, D)    # [B*L, D]
        x = self.mlp(x)                     # [B*L, 1]
        logits = x.view(B, L)               # [B, L]
        return logits
