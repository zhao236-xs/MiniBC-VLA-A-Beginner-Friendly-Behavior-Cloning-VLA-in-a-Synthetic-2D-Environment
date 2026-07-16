"""MiniBC-VLA 的统一配置。

初学者项目把常用超参数集中在这里，避免在多个文件中重复定义。
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
FIGURE_DIR = PROJECT_ROOT / "figures"
LOG_DIR = PROJECT_ROOT / "logs"

MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"
STATS_PATH = CHECKPOINT_DIR / "normalization_stats.pt"
HISTORY_PATH = LOG_DIR / "training_history.csv"


# ---------------------------------------------------------------------------
# 输入、输出与模型维度
# ---------------------------------------------------------------------------
IMAGE_SIZE = 64
VOCAB_SIZE = 30
TEXT_LENGTH = 8
STATE_DIM = 8
ACTION_DIM = 7

OBS_HORIZON = 2
ACTION_HORIZON = 5
HIDDEN_DIM = 128
TEMPORAL_POOLING = "attention"  # 可改为 "mean"


# ---------------------------------------------------------------------------
# 合成任务
# ---------------------------------------------------------------------------
EPISODE_LENGTH = 20
TRAIN_EPISODES = 160
TEST_EPISODES = 40

# 三条语言指令分别对应红、绿、蓝三个固定目标。
TARGET_POSITIONS = {
    0: (-0.7, 0.6),
    1: (0.7, 0.6),
    2: (0.0, -0.7),
}
TASK_NAMES = {0: "red", 1: "green", 2: "blue"}
TASK_COLORS = {
    0: (1.0, 0.0, 0.0),
    1: (0.0, 1.0, 0.0),
    2: (0.0, 0.0, 1.0),
}


# ---------------------------------------------------------------------------
# 训练与 rollout
# ---------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 2e-4

XY_LOSS_WEIGHT = 5.0
OTHER_LOSS_WEIGHT = 0.1
GRIPPER_LOSS_WEIGHT = 1.0

CONTROL_GAIN = 0.15
STOP_THRESHOLD = 0.05
MAX_ROLLOUT_STEPS = 40
MAX_ACTION = 0.12
EXECUTION_NOISE_STD = 0.003


def ensure_output_dirs() -> None:
    """创建训练、图片和日志输出目录。"""

    for directory in (CHECKPOINT_DIR, FIGURE_DIR, LOG_DIR):
        directory.mkdir(parents=True, exist_ok=True)

