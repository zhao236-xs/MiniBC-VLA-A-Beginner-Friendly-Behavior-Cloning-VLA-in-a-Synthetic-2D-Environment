# MiniBC-VLA

一个面向初学者的极简 **Vision-Language-Action（VLA）行为克隆项目**。

模型观察最近两帧合成图像，读取“到达红色 / 绿色 / 蓝色目标”的语言 token，结合机器人状态，预测未来 5 步动作块（action chunk）。项目重点不是追求真实机器人性能，而是完整跑通：

```text
数据生成 → 多模态编码 → 行为克隆训练 → 动作块预测 → 闭环 rollout → 结果可视化
```

> 这是学习型 Mini VLA，不是 OpenVLA、RT-2 或 π0 的复现，也不能直接控制真实机械臂。

## Features

- 三模态输入：图像历史、语言指令、机器人状态
- 小型 CNN 图像编码器
- Embedding + masked mean pooling 文本编码器
- MLP 状态编码器
- Mean / Attention 两种时间池化方式
- 未来 5 步动作块预测
- 状态与动作逐维归一化
- 加权行为克隆损失
- 闭环 rollout 与执行噪声
- 训练曲线、注意力权重、轨迹和成功率可视化
- CPU 可运行，无需下载预训练模型或真实机器人数据

## Architecture

![MiniBC-VLA architecture](figures/architecture.svg)

可编辑源文件：[figures/architecture.drawio](figures/architecture.drawio)。可以直接上传到 [draw.io](https://app.diagrams.net/) 修改。

数据 shape：

| 数据 | Shape | 含义 |
| --- | --- | --- |
| `image_history` | `[B, 2, 3, 64, 64]` | 最近两帧 RGB 图像 |
| `instruction_tokens` | `[B, 8]` | 颜色任务 token |
| `state_history` | `[B, 2, 8]` | 最近两步机器人状态 |
| `future_action_chunk` | `[B, 5, 7]` | 未来五步动作 |

## Project Structure

```text
minibc_vla/
├── config.py                 # 统一超参数和输出路径
├── dataset.py                # 合成 episode 与训练窗口
├── model.py                  # 三路编码、时间池化和动作头
├── train.py                  # 训练、验证、保存与可视化
├── rollout.py                # 单次/批量闭环推演
├── utils.py                  # 场景渲染、归一化和随机种子
├── requirements.txt
├── LICENSE
├── checkpoints/              # 模型和归一化统计
├── figures/                  # 架构图和实验图片
└── logs/                     # CSV/JSON 实验记录
```

## Installation

推荐使用 Python 3.10 或更高版本。

### Windows

```powershell
git clone <your-repository-url>
cd minibc_vla

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

如果只想直接运行下载后的文件夹：

```powershell
cd minibc_vla
pip install torch matplotlib
```

## Training

使用默认配置训练 40 个 epoch：

```powershell
python train.py
```

快速检查完整流程：

```powershell
python train.py --epochs 2
```

自定义训练参数：

```powershell
python train.py --epochs 60 --batch-size 32 --learning-rate 0.0002
```

训练完成后生成：

```text
checkpoints/best_model.pt
checkpoints/normalization_stats.pt
figures/training_curve.png
figures/attention_weights.png
logs/training_history.csv
logs/test_metrics.json
```

## Inference

一次前向推理的核心调用是：

```python
predicted_actions = model(
    image_history,
    instruction_tokens,
    state_history,
)

print(predicted_actions.shape)  # [B, 5, 7]
```

模型在训练时预测的是归一化动作。真正执行前，需要使用保存的 `action_normalizer` 进行反归一化；`rollout.py` 已经实现了这一过程。

## Rollout

先完成训练，再运行一次闭环推演：

```powershell
python rollout.py
```

关闭执行噪声，便于检查模型本身：

```powershell
python rollout.py --no-noise
```

批量运行 100 次并统计成功率：

```powershell
python rollout.py --runs 100
```

闭环 rollout 每一步都会重新执行：

```text
观察当前状态 → 模型预测动作块 → 只执行第 1 步 → 更新环境 → 重新观察
```

这和一次性执行完整动作块不同：如果模型有误差，下一步仍有机会根据最新状态进行修正。

## Visualization

| 文件 | 内容 |
| --- | --- |
| `figures/training_curve.png` | 训练集和测试集损失 |
| `figures/attention_weights.png` | 前帧/当前帧平均注意力 |
| `figures/rollout_trajectory.png` | 单次闭环轨迹 |
| `figures/final_distance_histogram.png` | 批量终点距离分布 |
| `figures/task_success_rate.png` | 红绿蓝任务成功率 |

所有数字结果同时保存到 `logs/`，方便后续画图或写报告。

## Results

本整理版不会在 README 中编造固定结果。训练后请从以下文件读取本机的真实结果：

```text
logs/test_metrics.json
logs/rollout_results.json
```

你在早期原型中已经得到过以下消融观察，可作为后续复现实验的参考：

| 原型设置 | 输入 | Horizon | 观察到的 Test Loss |
| --- | --- | ---: | ---: |
| Full | Image + Text + State | 10 | 约 `1e-4` |
| No State | Image + Text | 10 | 约 `0.0585`，出现过拟合 |
| Single Step | Image + Text + State | 1 | 约 `0.001` |

结论：显式机器人状态对从新位置出发的泛化非常重要。注意，不同 action horizon 下动作尺度不同，普通 MSE 不能直接横向比较。

## Configuration

常用参数都在 `config.py`：

```python
OBS_HORIZON = 2
ACTION_HORIZON = 5
TEMPORAL_POOLING = "attention"  # 或 "mean"
EPOCHS = 40
```

建议一次只修改一个变量，并保留对应的 `logs/` 结果，避免无法判断性能变化来自哪里。

## Learning Notes

建议按以下顺序阅读代码：

1. `dataset.py`：一个训练样本从哪里来？
2. `model.py`：三种输入怎样编码和融合？
3. `train.py`：预测值怎样与专家动作计算 loss？
4. `rollout.py`：离线预测怎样变成闭环控制？

下一步可以尝试：移除状态输入、切换 mean/attention、改变 action horizon，或把合成图像替换为真实摄像头图像。

## License

MIT License。允许学习、修改与分享，请保留许可证文件。

