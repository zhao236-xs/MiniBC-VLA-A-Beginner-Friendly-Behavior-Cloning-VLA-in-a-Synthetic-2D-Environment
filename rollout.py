"""在合成环境中执行闭环 rollout，并绘制轨迹与批量评估结果。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import (
    EXECUTION_NOISE_STD,
    FIGURE_DIR,
    LOG_DIR,
    MAX_ACTION,
    MAX_ROLLOUT_STEPS,
    MODEL_PATH,
    OBS_HORIZON,
    STATS_PATH,
    STOP_THRESHOLD,
    TASK_NAMES,
    ensure_output_dirs,
)
from model import MiniBCVLA
from utils import (
    Normalizer,
    build_state,
    build_tokens,
    get_device,
    get_target_position,
    render_scene,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    """读取 rollout 参数。"""

    parser = argparse.ArgumentParser(description="Run MiniBC-VLA rollout")
    parser.add_argument("--runs", type=int, default=1, help="rollout 次数")
    parser.add_argument("--seed", type=int, default=0, help="首个随机种子")
    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="关闭执行噪声，便于调试",
    )
    return parser.parse_args()

def load_trained_policy(
    device: torch.device,
) -> tuple[MiniBCVLA, Normalizer, Normalizer]:
    """加载训练好的模型和归一化统计量。"""

    if not MODEL_PATH.exists() or not STATS_PATH.exists():
        raise FileNotFoundError("未找到训练结果，请先运行：python train.py")

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    stats = torch.load(STATS_PATH, map_location="cpu", weights_only=False)

    model = MiniBCVLA().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    state_normalizer = Normalizer(stats["state_mean"], stats["state_std"])
    action_normalizer = Normalizer(stats["action_mean"], stats["action_std"])
    return model, state_normalizer, action_normalizer


def rollout_once(
    model: MiniBCVLA,
    state_normalizer: Normalizer,
    action_normalizer: Normalizer,
    device: torch.device,
    seed: int,
    add_noise: bool,
) -> dict:
    """执行一次“观察 → 预测 → 执行 → 再观察”的闭环推演。"""

    set_seed(seed)
    task_id = int(torch.randint(0, 3, ()).item())
    current_xy = torch.empty(2).uniform_(-1.0, 1.0)
    start_xy = current_xy.clone()
    target_xy = get_target_position(task_id)
    gripper_state = 0.0

    initial_image = render_scene(current_xy)
    initial_state = state_normalizer.normalize(
        build_state(current_xy, gripper_state)
    )
    image_history = [initial_image.clone() for _ in range(OBS_HORIZON)]
    state_history = [initial_state.clone() for _ in range(OBS_HORIZON)]
    tokens = build_tokens(task_id)
    trajectory = [current_xy.clone()]
    success = False

    with torch.no_grad():
        for step in range(1, MAX_ROLLOUT_STEPS + 1):
            image_input = torch.stack(image_history).unsqueeze(0).to(device)
            state_input = torch.stack(state_history).unsqueeze(0).to(device)
            token_input = tokens.unsqueeze(0).to(device)

            predicted_normalized_chunk = model(
                image_input,
                token_input,
                state_input,
            )[0].cpu()
            predicted_chunk = action_normalizer.denormalize(
                predicted_normalized_chunk
            )

            action = predicted_chunk[0]
            action_xy = torch.clamp(action[:2], -MAX_ACTION, MAX_ACTION)
            if add_noise:
                action_xy = action_xy + torch.randn(2) * EXECUTION_NOISE_STD

            current_xy = (current_xy + action_xy).clamp(-1.0, 1.0)
            gripper_state = float(action[6] > 0.5)
            trajectory.append(current_xy.clone())

            distance = torch.linalg.vector_norm(target_xy - current_xy).item()
            if distance < STOP_THRESHOLD:
                success = True
                break

            new_image = render_scene(current_xy)
            new_state = state_normalizer.normalize(
                build_state(current_xy, gripper_state)
            )
            image_history = image_history[1:] + [new_image]
            state_history = state_history[1:] + [new_state]

    final_distance = torch.linalg.vector_norm(target_xy - current_xy).item()
    return {
        "seed": seed,
        "task_id": task_id,
        "task_name": TASK_NAMES[task_id],
        "success": success,
        "used_steps": step,
        "final_distance": final_distance,
        "start": start_xy.tolist(),
        "target": target_xy.tolist(),
        "final": current_xy.tolist(),
        "trajectory": [point.tolist() for point in trajectory],
    }


def plot_trajectory(result: dict) -> None:
    """保存单次 rollout 的二维轨迹图。"""

    trajectory = torch.tensor(result["trajectory"])
    start = torch.tensor(result["start"])
    target = torch.tensor(result["target"])

    plt.figure(figsize=(6, 6))
    plt.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        marker="o",
        markersize=4,
        color="#2563eb",
        label="Robot path",
    )
    plt.scatter(start[0], start[1], marker="s", s=90, color="green", label="Start")
    plt.scatter(target[0], target[1], marker="x", s=120, color="red", label="Target")
    plt.xlim(-1.05, 1.05)
    plt.ylim(-1.05, 1.05)
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")
    plt.title(
        f"Closed-loop Rollout ({result['task_name'].title()} Target)"
    )
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "rollout_trajectory.png", dpi=160)
    plt.close()


def summarize_results(results: list[dict]) -> dict:
    """统计整体和分任务成功率。"""

    task_results: dict[int, list[dict]] = defaultdict(list)
    for result in results:
        task_results[result["task_id"]].append(result)

    summary = {
        "num_rollouts": len(results),
        "success_rate": sum(result["success"] for result in results) / len(results),
        "mean_final_distance": sum(
            result["final_distance"] for result in results
        )
        / len(results),
        "mean_steps": sum(result["used_steps"] for result in results) / len(results),
        "task_success_rate": {},
    }

    for task_id in range(3):
        items = task_results[task_id]
        summary["task_success_rate"][TASK_NAMES[task_id]] = (
            sum(item["success"] for item in items) / len(items) if items else 0.0
        )
    return summary


def plot_batch_results(results: list[dict], summary: dict) -> None:
    """绘制终点距离直方图与三类任务成功率柱状图。"""

    distances = [result["final_distance"] for result in results]
    plt.figure(figsize=(7, 4.5))
    plt.hist(distances, bins=20, color="#7dd3fc", edgecolor="black")
    plt.xlabel("Final distance to target")
    plt.ylabel("Count")
    plt.title("Rollout Final Distance Distribution")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "final_distance_histogram.png", dpi=160)
    plt.close()

    labels = ["Red", "Green", "Blue"]
    rates = [
        summary["task_success_rate"]["red"],
        summary["task_success_rate"]["green"],
        summary["task_success_rate"]["blue"],
    ]
    plt.figure(figsize=(6, 4.5))
    bars = plt.bar(labels, rates, color=["#ef4444", "#22c55e", "#3b82f6"])
    for bar, rate in zip(bars, rates):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.02,
            f"{rate:.1%}",
            ha="center",
        )
    plt.ylim(0.0, 1.08)
    plt.ylabel("Success rate")
    plt.title("Success Rate by Target Color")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "task_success_rate.png", dpi=160)
    plt.close()


def main() -> None:
    """完整 rollout 入口。"""

    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs 必须大于等于 1")

    ensure_output_dirs()
    device = get_device()
    model, state_normalizer, action_normalizer = load_trained_policy(device)

    results = []
    for run_index in range(args.runs):
        result = rollout_once(
            model=model,
            state_normalizer=state_normalizer,
            action_normalizer=action_normalizer,
            device=device,
            seed=args.seed + run_index,
            add_noise=not args.no_noise,
        )
        results.append(result)

    plot_trajectory(results[0])
    summary = summarize_results(results)
    if args.runs > 1:
        plot_batch_results(results, summary)

    with (LOG_DIR / "rollout_results.json").open("w", encoding="utf-8") as file:
        json.dump(
            {"summary": summary, "results": results},
            file,
            ensure_ascii=False,
            indent=2,
        )

    first = results[0]
    print("===== Closed-loop Rollout =====")
    print(f"Task: {first['task_name']} target")
    print(f"Start: {first['start']}")
    print(f"Target: {first['target']}")
    print(f"Final: {first['final']}")
    print(f"Success: {first['success']}")
    print(f"Final distance: {first['final_distance']:.4f}")
    if args.runs > 1:
        print(f"Overall success rate: {summary['success_rate']:.2%}")
        print(f"Mean final distance: {summary['mean_final_distance']:.4f}")


if __name__ == "__main__":
    main()
