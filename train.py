"""训练 MiniBC-VLA，并保存模型、日志和可视化结果。"""

from __future__ import annotations

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import (
    ACTION_HORIZON,
    BATCH_SIZE,
    EPOCHS,
    FIGURE_DIR,
    GRIPPER_LOSS_WEIGHT,
    HISTORY_PATH,
    LEARNING_RATE,
    LOG_DIR,
    MODEL_PATH,
    OTHER_LOSS_WEIGHT,
    SEED,
    STATS_PATH,
    TEMPORAL_POOLING,
    TEST_EPISODES,
    TRAIN_EPISODES,
    XY_LOSS_WEIGHT,
    ensure_output_dirs,
)
from dataset import EpisodeReachDataset
from model import MiniBCVLA
from utils import (
    Normalizer,
    compute_normalization_stats,
    get_device,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    """读取命令行训练参数。"""

    parser = argparse.ArgumentParser(description="Train MiniBC-VLA")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    return parser.parse_args()


def weighted_bc_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """计算加权行为克隆损失，并返回各部分损失。"""

    xy_loss = nn.functional.mse_loss(prediction[:, :, :2], target[:, :, :2])
    other_loss = nn.functional.mse_loss(prediction[:, :, 2:6], target[:, :, 2:6])
    gripper_loss = nn.functional.mse_loss(prediction[:, :, 6], target[:, :, 6])
    total_loss = (
        XY_LOSS_WEIGHT * xy_loss
        + OTHER_LOSS_WEIGHT * other_loss
        + GRIPPER_LOSS_WEIGHT * gripper_loss
    )
    return {
        "total": total_loss,
        "xy": xy_loss,
        "other": other_loss,
        "gripper": gripper_loss,
    }


def run_epoch(
    model: MiniBCVLA,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    """运行一个训练或验证 epoch；optimizer 为 None 时只做验证。"""

    is_training = optimizer is not None
    model.train(is_training)
    totals = {"total": 0.0, "xy": 0.0, "other": 0.0, "gripper": 0.0}
    sample_count = 0

    for image_history, tokens, state_history, target_actions in loader:
        image_history = image_history.to(device)
        tokens = tokens.to(device)
        state_history = state_history.to(device)
        target_actions = target_actions.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            predicted_actions = model(image_history, tokens, state_history)
            losses = weighted_bc_loss(predicted_actions, target_actions)
            if is_training:
                losses["total"].backward()
                optimizer.step()

        batch_size = image_history.shape[0]
        sample_count += batch_size
        for name in totals:
            totals[name] += losses[name].item() * batch_size

    return {name: value / sample_count for name, value in totals.items()}


def save_training_history(history: list[dict[str, float]]) -> None:
    """保存 CSV 日志并绘制训练/验证损失曲线。"""

    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    test_loss = [row["test_loss"] for row in history]

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train_loss, label="Train loss", linewidth=2)
    plt.plot(epochs, test_loss, label="Test loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Weighted BC loss")
    plt.title("MiniBC-VLA Training Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "training_curve.png", dpi=160)
    plt.close()


def evaluate_action_chunks(
    model: MiniBCVLA,
    loader: DataLoader,
    action_normalizer: Normalizer,
    device: torch.device,
) -> dict[str, float]:
    """在原始动作尺度上计算动作块终点误差与 XY MSE。"""

    model.eval()
    endpoint_error_sum = 0.0
    xy_squared_error_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for image_history, tokens, state_history, target_actions in loader:
            image_history = image_history.to(device)
            tokens = tokens.to(device)
            state_history = state_history.to(device)
            target_actions = target_actions.to(device)

            predicted_actions = model(image_history, tokens, state_history)
            prediction_raw = action_normalizer.denormalize(predicted_actions)
            target_raw = action_normalizer.denormalize(target_actions)

            prediction_delta = prediction_raw[:, :, :2].sum(dim=1)
            target_delta = target_raw[:, :, :2].sum(dim=1)
            endpoint_errors = torch.linalg.vector_norm(
                prediction_delta - target_delta, dim=1
            )

            endpoint_error_sum += endpoint_errors.sum().item()
            xy_squared_error_sum += (
                (prediction_raw[:, :, :2] - target_raw[:, :, :2]) ** 2
            ).sum().item()
            sample_count += image_history.shape[0]

    return {
        "mean_chunk_endpoint_error": endpoint_error_sum / sample_count,
        "xy_mse": xy_squared_error_sum / (sample_count * ACTION_HORIZON * 2),
    }


def visualize_attention(
    model: MiniBCVLA,
    dataset: EpisodeReachDataset,
    device: torch.device,
) -> None:
    """绘制每类任务的平均图像历史注意力权重。"""

    if TEMPORAL_POOLING != "attention":
        return

    weights_by_task: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: []}
    model.eval()

    with torch.no_grad():
        for index in range(len(dataset)):
            images, tokens, states, _ = dataset[index]
            task_id = int(tokens[0].item() - 1)
            if len(weights_by_task[task_id]) >= 30:
                continue

            _, weights = model(
                images.unsqueeze(0).to(device),
                tokens.unsqueeze(0).to(device),
                states.unsqueeze(0).to(device),
                return_attention=True,
            )
            weights_by_task[task_id].append(weights.squeeze(0).squeeze(-1).cpu())

            if all(len(items) >= 30 for items in weights_by_task.values()):
                break

    task_labels = ["Red", "Green", "Blue"]
    previous_weights = []
    current_weights = []
    for task_id in range(3):
        if not weights_by_task[task_id]:
            previous_weights.append(0.0)
            current_weights.append(0.0)
            continue
        stacked = torch.stack(weights_by_task[task_id])
        average = stacked.mean(dim=0)
        previous_weights.append(float(average[0]))
        current_weights.append(float(average[1]))

    x_positions = torch.arange(3).numpy()
    bar_width = 0.35
    plt.figure(figsize=(7, 4.5))
    plt.bar(
        x_positions - bar_width / 2,
        previous_weights,
        bar_width,
        label="Previous frame",
        color="#8c8c8c",
    )
    plt.bar(
        x_positions + bar_width / 2,
        current_weights,
        bar_width,
        label="Current frame",
        color="#f59e0b",
    )
    plt.xticks(x_positions, task_labels)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Attention weight")
    plt.title("Average Temporal Attention")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "attention_weights.png", dpi=160)
    plt.close()


def main() -> None:
    """完整训练入口。"""

    args = parse_args()
    ensure_output_dirs()
    set_seed(SEED)
    device = get_device()

    print(f"Device: {device}")
    print(f"Temporal pooling: {TEMPORAL_POOLING}")

    raw_train_dataset = EpisodeReachDataset(
        num_episodes=TRAIN_EPISODES,
        seed=SEED,
    )
    stats = compute_normalization_stats(raw_train_dataset.episodes)
    torch.save(stats, STATS_PATH)

    state_normalizer = Normalizer(stats["state_mean"], stats["state_std"])
    action_normalizer = Normalizer(stats["action_mean"], stats["action_std"])

    train_dataset = EpisodeReachDataset(
        num_episodes=TRAIN_EPISODES,
        seed=SEED,
        state_normalizer=state_normalizer,
        action_normalizer=action_normalizer,
    )
    test_dataset = EpisodeReachDataset(
        num_episodes=TEST_EPISODES,
        seed=2026,
        state_normalizer=state_normalizer,
        action_normalizer=action_normalizer,
    )

    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = MiniBCVLA().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_test_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        test_metrics = run_epoch(model, test_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["total"],
                "test_loss": test_metrics["total"],
                "test_xy_loss": test_metrics["xy"],
                "test_gripper_loss": test_metrics["gripper"],
            }
        )

        if test_metrics["total"] < best_test_loss:
            best_test_loss = test_metrics["total"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_test_loss": best_test_loss,
                    "temporal_pooling": TEMPORAL_POOLING,
                },
                MODEL_PATH,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"train={train_metrics['total']:.6f} | "
                f"test={test_metrics['total']:.6f}"
            )

    save_training_history(history)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_metrics = evaluate_action_chunks(
        model, test_loader, action_normalizer, device
    )
    final_metrics["best_test_loss"] = best_test_loss

    with (LOG_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(final_metrics, file, ensure_ascii=False, indent=2)

    visualize_attention(model, test_dataset, device)

    print(f"Best model: {MODEL_PATH}")
    print(f"Training curve: {FIGURE_DIR / 'training_curve.png'}")
    print(
        "Mean 5-step endpoint error: "
        f"{final_metrics['mean_chunk_endpoint_error']:.6f}"
    )


if __name__ == "__main__":
    main()
