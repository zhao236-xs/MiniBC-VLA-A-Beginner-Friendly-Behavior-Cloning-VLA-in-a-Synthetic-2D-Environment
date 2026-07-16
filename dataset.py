"""合成 episode 数据集。

任务是让白色机器人根据语言指令移动到红、绿或蓝色目标。数据完全由
程序生成，因此适合用来学习 VLA 的输入输出形式，而不是追求真实机器人性能。
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from config import (
    ACTION_DIM,
    ACTION_HORIZON,
    CONTROL_GAIN,
    EPISODE_LENGTH,
    OBS_HORIZON,
    STOP_THRESHOLD,
)
from utils import (
    Normalizer,
    build_state,
    build_tokens,
    get_target_position,
    render_scene,
    validate_tensor_shapes,
)


def generate_single_episode(
    task_id: int,
    generator: torch.Generator,
) -> dict[str, torch.Tensor | int]:
    """生成一条带图像、状态、动作和语言指令的专家轨迹。"""

    target_xy = get_target_position(task_id)
    current_xy = torch.empty(2).uniform_(-1.0, 1.0, generator=generator)
    gripper_state = 0.0

    images: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []

    for _ in range(EPISODE_LENGTH):
        images.append(render_scene(current_xy))
        states.append(build_state(current_xy, gripper_state))

        delta_xy = target_xy - current_xy
        step_xy = CONTROL_GAIN * delta_xy

        action = torch.zeros(ACTION_DIM, dtype=torch.float32)
        action[:2] = step_xy

        next_xy = current_xy + step_xy
        if torch.linalg.vector_norm(target_xy - next_xy) < STOP_THRESHOLD:
            gripper_state = 1.0
        action[6] = gripper_state

        actions.append(action)
        current_xy = next_xy

    return {
        "images": torch.stack(images),
        "states": torch.stack(states),
        "actions": torch.stack(actions),
        "tokens": build_tokens(task_id),
        "task_id": task_id,
    }


class EpisodeReachDataset(Dataset):
    """把完整 episode 切成“历史观察 → 未来动作块”的训练样本。

    每个样本包含：
        image_history: [obs_horizon, 3, 64, 64]
        instruction_tokens: [text_length]
        state_history: [obs_horizon, state_dim]
        target_action_chunk: [action_horizon, action_dim]
    """

    def __init__(
        self,
        num_episodes: int,
        seed: int,
        state_normalizer: Normalizer | None = None,
        action_normalizer: Normalizer | None = None,
    ) -> None:
        super().__init__()
        self.state_normalizer = state_normalizer
        self.action_normalizer = action_normalizer

        generator = torch.Generator().manual_seed(seed)
        self.episodes = []
        for _ in range(num_episodes):
            task_id = int(torch.randint(0, 3, (), generator=generator).item())
            self.episodes.append(generate_single_episode(task_id, generator))

        self.sample_index: list[tuple[int, int]] = []
        first_valid_t = OBS_HORIZON - 1
        last_valid_t = EPISODE_LENGTH - ACTION_HORIZON
        for episode_index in range(len(self.episodes)):
            for time_index in range(first_valid_t, last_valid_t + 1):
                self.sample_index.append((episode_index, time_index))

    def __len__(self) -> int:
        """返回可用于训练的时间窗口数量。"""

        return len(self.sample_index)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """读取一个历史观察窗口及其未来动作标签。"""

        episode_index, time_index = self.sample_index[index]
        episode = self.episodes[episode_index]
        history_start = time_index - OBS_HORIZON + 1

        image_history = episode["images"][history_start : time_index + 1].clone()
        state_history = episode["states"][history_start : time_index + 1].clone()
        tokens = episode["tokens"].clone()
        action_chunk = episode["actions"][
            time_index : time_index + ACTION_HORIZON
        ].clone()

        if self.state_normalizer is not None:
            state_history = self.state_normalizer.normalize(state_history)
        if self.action_normalizer is not None:
            action_chunk = self.action_normalizer.normalize(action_chunk)

        validate_tensor_shapes(image_history, tokens, state_history, action_chunk)
        return image_history, tokens, state_history, action_chunk

