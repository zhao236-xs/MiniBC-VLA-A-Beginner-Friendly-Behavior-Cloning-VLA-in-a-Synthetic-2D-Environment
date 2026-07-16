"""MiniBC-VLA 模型：图像历史 + 语言指令 + 机器人状态 → 动作块。"""

from __future__ import annotations

import torch
from torch import nn

from config import (
    ACTION_DIM,
    ACTION_HORIZON,
    HIDDEN_DIM,
    STATE_DIM,
    TEMPORAL_POOLING,
    VOCAB_SIZE,
)


class ImageEncoder(nn.Module):
    """用小型 CNN 把单帧 RGB 图像编码成固定长度特征。"""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, output_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """输入 [B,3,64,64]，输出 [B,D]。"""

        return self.network(images)


class TextEncoder(nn.Module):
    """用 Embedding 和 masked mean pooling 编码离散语言 token。"""

    def __init__(self, vocab_size: int, output_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, output_dim, padding_idx=0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """输入 [B,L]，输出 [B,D]。"""

        embedded = self.embedding(tokens)
        valid_mask = (tokens != 0).unsqueeze(-1)
        summed = (embedded * valid_mask).sum(dim=1)
        counts = valid_mask.sum(dim=1).clamp(min=1)
        return summed / counts


class StateEncoder(nn.Module):
    """用 MLP 编码机器人本体状态。"""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """输入 [B,state_dim]，输出 [B,D]。"""

        return self.network(states)


class TemporalAttentionPool(nn.Module):
    """学习每一帧的重要程度，再把时间维聚合成单个特征。"""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入 [B,K,D]，返回 pooled [B,D] 与 weights [B,K,1]。"""

        scores = self.score_network(sequence)
        weights = torch.softmax(scores, dim=1)
        pooled = (sequence * weights).sum(dim=1)
        return pooled, weights


class MiniBCVLA(nn.Module):
    """Mini Vision-Language-Action behavior-cloning model.

    Inputs:
        image_history: [B, observation_horizon, 3, 64, 64]
        instruction_tokens: [B, text_length]
        state_history: [B, observation_horizon, state_dim]

    Outputs:
        future action chunk: [B, action_horizon, action_dim]
    """

    def __init__(self) -> None:
        super().__init__()
        if TEMPORAL_POOLING not in {"mean", "attention"}:
            raise ValueError("TEMPORAL_POOLING 必须是 'mean' 或 'attention'")

        self.image_encoder = ImageEncoder(HIDDEN_DIM)
        self.text_encoder = TextEncoder(VOCAB_SIZE, HIDDEN_DIM)
        self.state_encoder = StateEncoder(STATE_DIM, HIDDEN_DIM)
        self.image_temporal_pool = TemporalAttentionPool(HIDDEN_DIM)

        self.fusion_network = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 3, HIDDEN_DIM * 2),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM * 2, HIDDEN_DIM),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(HIDDEN_DIM, ACTION_HORIZON * ACTION_DIM)

    def forward(
        self,
        image_history: torch.Tensor,
        instruction_tokens: torch.Tensor,
        state_history: torch.Tensor,
        return_attention: bool = False,
    ):
        """融合三路输入并预测未来动作块。"""

        batch_size, history_length, channels, height, width = image_history.shape

        flat_images = image_history.reshape(-1, channels, height, width)
        frame_image_features = self.image_encoder(flat_images)
        frame_image_features = frame_image_features.reshape(
            batch_size, history_length, HIDDEN_DIM
        )

        if TEMPORAL_POOLING == "attention":
            image_feature, attention_weights = self.image_temporal_pool(
                frame_image_features
            )
        else:
            image_feature = frame_image_features.mean(dim=1)
            attention_weights = None

        text_feature = self.text_encoder(instruction_tokens)

        flat_states = state_history.reshape(-1, state_history.shape[-1])
        frame_state_features = self.state_encoder(flat_states)
        frame_state_features = frame_state_features.reshape(
            batch_size, history_length, HIDDEN_DIM
        )
        state_feature = frame_state_features.mean(dim=1)

        fused = torch.cat(
            [image_feature, text_feature, state_feature], dim=-1
        )
        fused = self.fusion_network(fused)
        actions = self.action_head(fused)
        actions = actions.reshape(batch_size, ACTION_HORIZON, ACTION_DIM)

        if return_attention:
            return actions, attention_weights
        return actions
