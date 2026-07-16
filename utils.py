"""MiniBC-VLA 共用的数据构造、归一化和可复现工具。"""

from __future__ import annotations

import random
from collections.abc import Iterable

import torch

from config import (
    ACTION_DIM,
    IMAGE_SIZE,
    SEED,
    STATE_DIM,
    TARGET_POSITIONS,
    TASK_COLORS,
    TEXT_LENGTH,
)


class Normalizer:
    """使用逐维均值和标准差进行标准化与反标准化。"""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean = mean
        self.std = std.clamp(min=1e-6)

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        """将原始数值转换为零均值、单位尺度附近的数值。"""

        mean = self.mean.to(value.device)
        std = self.std.to(value.device)
        return (value - mean) / std

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        """将标准化数值还原到原始尺度。"""

        mean = self.mean.to(value.device)
        std = self.std.to(value.device)
        return value * std + mean


def set_seed(seed: int = SEED) -> None:
    """固定 Python 与 PyTorch 的随机种子，使实验尽量可复现。"""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """优先使用 CUDA，否则使用 CPU。"""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_target_position(task_id: int) -> torch.Tensor:
    """根据任务编号返回二维目标坐标。"""

    return torch.tensor(TARGET_POSITIONS[task_id], dtype=torch.float32)


def coord_to_pixel(value: float) -> int:
    """把 [-1, 1] 的世界坐标转换为图像像素坐标。"""

    pixel = int((float(value) + 1.0) / 2.0 * (IMAGE_SIZE - 1))
    return max(0, min(IMAGE_SIZE - 1, pixel))


def draw_square(
    image: torch.Tensor,
    x: int,
    y: int,
    color: tuple[float, float, float],
    half_size: int = 1,
) -> None:
    """在 CHW 图像张量中绘制一个小色块。"""

    for dx in range(-half_size, half_size + 1):
        for dy in range(-half_size, half_size + 1):
            px, py = x + dx, y + dy
            if 0 <= px < IMAGE_SIZE and 0 <= py < IMAGE_SIZE:
                image[:, py, px] = torch.tensor(color, dtype=image.dtype)


def render_scene(current_xy: torch.Tensor) -> torch.Tensor:
    """生成包含白色机器人和红绿蓝目标的 64×64 合成图像。"""

    image = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)

    robot_x = coord_to_pixel(current_xy[0])
    robot_y = IMAGE_SIZE - 1 - coord_to_pixel(current_xy[1])
    draw_square(image, robot_x, robot_y, (1.0, 1.0, 1.0))

    for task_id in TARGET_POSITIONS:
        target = get_target_position(task_id)
        target_x = coord_to_pixel(target[0])
        target_y = IMAGE_SIZE - 1 - coord_to_pixel(target[1])
        draw_square(image, target_x, target_y, TASK_COLORS[task_id])

    return image


def build_tokens(task_id: int) -> torch.Tensor:
    """构造离散语言 token；0 是 padding，1/2/3 表示三种颜色任务。"""

    tokens = torch.zeros(TEXT_LENGTH, dtype=torch.long)
    tokens[0] = task_id + 1
    return tokens


def build_state(current_xy: torch.Tensor, gripper: float = 0.0) -> torch.Tensor:
    """构造 8 维机器人状态：[x, y, gripper, 0, 0, 0, 0, 0]。"""

    state = torch.zeros(STATE_DIM, dtype=torch.float32)
    state[:2] = current_xy
    state[2] = gripper
    return state


def compute_normalization_stats(
    episodes: Iterable[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """从训练 episode 统计状态与动作的逐维均值、标准差。"""

    episode_list = list(episodes)
    all_states = torch.cat([episode["states"] for episode in episode_list], dim=0)
    all_actions = torch.cat([episode["actions"] for episode in episode_list], dim=0)

    return {
        "state_mean": all_states.mean(dim=0),
        "state_std": all_states.std(dim=0).clamp(min=1e-6),
        "action_mean": all_actions.mean(dim=0),
        "action_std": all_actions.std(dim=0).clamp(min=1e-6),
    }


def validate_tensor_shapes(
    image_history: torch.Tensor,
    tokens: torch.Tensor,
    state_history: torch.Tensor,
    action_chunk: torch.Tensor,
) -> None:
    """给出早期、清晰的 shape 错误，方便初学者定位数据问题。"""

    if image_history.ndim != 4:
        raise ValueError(f"image_history 应为 [K,C,H,W]，实际为 {image_history.shape}")
    if tokens.shape != (TEXT_LENGTH,):
        raise ValueError(f"tokens 应为 [{TEXT_LENGTH}]，实际为 {tokens.shape}")
    if state_history.ndim != 2 or state_history.shape[-1] != STATE_DIM:
        raise ValueError(f"state_history 最后一维应为 {STATE_DIM}，实际为 {state_history.shape}")
    if action_chunk.ndim != 2 or action_chunk.shape[-1] != ACTION_DIM:
        raise ValueError(f"action_chunk 最后一维应为 {ACTION_DIM}，实际为 {action_chunk.shape}")

