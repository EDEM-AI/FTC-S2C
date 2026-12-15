#!/usr/bin/env python3
"""Train a task-progress reward model from vision and robot state."""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import random
from datetime import datetime
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from serl_launcher.networks.progress_reward import (
    ARCHITECTURE_NAME,
    ProgressHead,
    ResNetExtractor,
    get_observation_image,
    get_observation_state,
    image_to_pil,
    transform_images,
)

CACHE_VERSION = 1


def log(message: str) -> None:
    """Print a training message immediately."""
    print(message, flush=True)


def set_seed(seed: int) -> None:
    """Set the Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _scalar(value, default: float = 0.0) -> float:
    """Convert a scalar or single-element array into a float safely."""
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    return float(array.reshape(-1)[-1])


def transition_is_done(transition: Mapping) -> bool:
    """Handle common termination fields and mask-based termination."""
    for key in ("dones", "done", "terminated", "truncated"):
        if key in transition and bool(_scalar(transition[key])):
            return True
    return "masks" in transition and _scalar(transition["masks"], 1.0) <= 0.0


def split_transitions(transitions: Sequence[Mapping]) -> List[List[Mapping]]:
    """Split a continuous transition sequence at termination markers."""
    if not transitions:
        return []
    if not any(transition_is_done(transition) for transition in transitions):
        return [list(transitions)]

    trajectories: List[List[Mapping]] = []
    current: List[Mapping] = []
    for transition in transitions:
        current.append(transition)
        if transition_is_done(transition):
            trajectories.append(current)
            current = []
    if current:
        log(f"[数据] 忽略未结束的尾部片段，共 {len(current)} 步")
    return trajectories


def _extract_transition_lists(payload) -> List[List[Mapping]]:
    """Extract trajectory lists from common pickle container formats."""
    if isinstance(payload, Mapping):
        for key in ("transitions", "data", "trajectory"):
            if key in payload:
                return _extract_transition_lists(payload[key])
        raise ValueError("pickle 字典中没有 transitions、data 或 trajectory 字段")

    if not isinstance(payload, (list, tuple)):
        raise TypeError(f"不支持的 pickle 根对象类型: {type(payload).__name__}")
    if not payload:
        return []
    if isinstance(payload[0], Mapping):
        return split_transitions(payload)

    trajectories: List[List[Mapping]] = []
    for item in payload:
        trajectories.extend(_extract_transition_lists(item))
    return trajectories


def discover_data_files(data_dir: str, pattern: str) -> List[str]:
    """Discover training files in a stable order."""
    files = sorted(glob.glob(os.path.join(data_dir, pattern), recursive=True))
    if not files:
        raise FileNotFoundError(f"在 {data_dir!r} 中找不到匹配 {pattern!r} 的文件")
    return files


def load_trajectories(
    files: Iterable[str],
    only_success: bool,
    success_threshold: float,
) -> List[List[Mapping]]:
    """Load trajectories and optionally filter successes by terminal reward."""
    trajectories: List[List[Mapping]] = []
    for path in files:
        with open(path, "rb") as file:
            payload = pickle.load(file)
        loaded = _extract_transition_lists(payload)
        if only_success:
            loaded = [
                trajectory
                for trajectory in loaded
                if _scalar(trajectory[-1].get("rewards"), 0.0) >= success_threshold
            ]
        trajectories.extend(trajectory for trajectory in loaded if trajectory)
        log(f"[数据] {path}: 读取 {len(loaded)} 条轨迹")
    if not trajectories:
        raise ValueError("筛选后没有可用于训练的轨迹")
    return trajectories


def _extract_features(
    extractor: ResNetExtractor,
    images,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """Extract image features in batches and keep the result on CPU."""
    features = []
    for start in range(0, len(images), batch_size):
        batch = transform_images(images[start : start + batch_size]).to(device)
        with torch.no_grad():
            features.append(extractor(batch).cpu())
    return torch.cat(features, dim=0)


def _cache_metadata(args: argparse.Namespace, files: Sequence[str]) -> Dict:
    """Record cache-relevant inputs to prevent stale cache reuse."""
    return {
        "version": CACHE_VERSION,
        "files": [
            {
                "path": os.path.abspath(path),
                "size": os.path.getsize(path),
                "mtime_ns": os.stat(path).st_mtime_ns,
            }
            for path in files
        ],
        "side_key": args.side_key,
        "wrist_key": args.wrist_key,
        "state_keys": args.state_keys,
        "gamma": args.gamma,
        "only_success": args.only_success,
        "success_threshold": args.success_threshold,
        "use_recorded_rewards": args.use_recorded_rewards,
        "terminal_reward": args.terminal_reward,
    }


def build_feature_cache(
    trajectories: Sequence[Sequence[Mapping]],
    metadata: Dict,
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    """Extract current, next, and initial features with supervision targets."""
    device = torch.device(args.device)
    extractor = ResNetExtractor(pretrained=True).to(device).eval()

    side_images = []
    wrist_images = []
    next_side_images = []
    next_wrist_images = []
    initial_side_images = []
    initial_wrist_images = []
    states = []
    next_states = []
    initial_states = []
    progress_targets = []
    mc_returns = []
    rewards = []
    dones = []
    step_ids = []
    trajectory_lengths = []

    expected_state_dim = None
    for trajectory_index, trajectory in enumerate(trajectories):
        length = len(trajectory)
        initial_observation = trajectory[0]["observations"]
        initial_side = image_to_pil(
            get_observation_image(initial_observation, args.side_key)
        )
        initial_wrist = image_to_pil(
            get_observation_image(initial_observation, args.wrist_key)
        )
        initial_state = get_observation_state(initial_observation, args.state_keys)
        expected_state_dim = expected_state_dim or initial_state.size
        if initial_state.size != expected_state_dim:
            raise ValueError("不同轨迹的状态维度不一致")

        trajectory_rewards = np.array(
            [_scalar(transition.get("rewards"), 0.0) for transition in trajectory],
            dtype=np.float32,
        )
        if not args.use_recorded_rewards:
            trajectory_rewards.fill(0.0)
            trajectory_rewards[-1] = args.terminal_reward

        trajectory_returns = np.zeros(length, dtype=np.float32)
        running_return = 0.0
        for step in range(length - 1, -1, -1):
            running_return = trajectory_rewards[step] + args.gamma * running_return
            trajectory_returns[step] = running_return

        denominator = max(length - 1, 1)
        for step, transition in enumerate(trajectory):
            observation = transition["observations"]
            next_observation = transition["next_observations"]
            state = get_observation_state(observation, args.state_keys)
            next_state = get_observation_state(next_observation, args.state_keys)
            if (
                state.size != expected_state_dim
                or next_state.size != expected_state_dim
            ):
                raise ValueError(
                    f"轨迹 {trajectory_index} 第 {step} 步的状态维度不一致"
                )

            side_images.append(
                image_to_pil(get_observation_image(observation, args.side_key))
            )
            wrist_images.append(
                image_to_pil(get_observation_image(observation, args.wrist_key))
            )
            next_side_images.append(
                image_to_pil(get_observation_image(next_observation, args.side_key))
            )
            next_wrist_images.append(
                image_to_pil(get_observation_image(next_observation, args.wrist_key))
            )
            initial_side_images.append(initial_side)
            initial_wrist_images.append(initial_wrist)
            states.append(state)
            next_states.append(next_state)
            initial_states.append(initial_state)
            progress_targets.append(step / denominator)
            mc_returns.append(trajectory_returns[step])
            rewards.append(trajectory_rewards[step])
            dones.append(float(step == length - 1))
            step_ids.append(step)
            trajectory_lengths.append(length)

    log(f"[缓存] 开始提取 {len(states)} 个 transition 的 ResNet-18 特征")
    cache = {
        "metadata": metadata,
        "side_features": _extract_features(
            extractor, side_images, device, args.feature_batch_size
        ),
        "wrist_features": _extract_features(
            extractor, wrist_images, device, args.feature_batch_size
        ),
        "next_side_features": _extract_features(
            extractor, next_side_images, device, args.feature_batch_size
        ),
        "next_wrist_features": _extract_features(
            extractor, next_wrist_images, device, args.feature_batch_size
        ),
        "initial_side_features": _extract_features(
            extractor, initial_side_images, device, args.feature_batch_size
        ),
        "initial_wrist_features": _extract_features(
            extractor, initial_wrist_images, device, args.feature_batch_size
        ),
        "states": torch.as_tensor(np.stack(states), dtype=torch.float32),
        "next_states": torch.as_tensor(np.stack(next_states), dtype=torch.float32),
        "initial_states": torch.as_tensor(
            np.stack(initial_states), dtype=torch.float32
        ),
        "progress": torch.as_tensor(progress_targets, dtype=torch.float32),
        "mc_returns": torch.as_tensor(mc_returns, dtype=torch.float32),
        "rewards": torch.as_tensor(rewards, dtype=torch.float32),
        "dones": torch.as_tensor(dones, dtype=torch.float32),
        "step_ids": torch.as_tensor(step_ids, dtype=torch.long),
        "trajectory_lengths": torch.as_tensor(trajectory_lengths, dtype=torch.long),
    }
    return cache


def load_or_build_cache(args: argparse.Namespace, files: Sequence[str]) -> Dict:
    """Reuse the feature cache only when inputs and configuration match."""
    metadata = _cache_metadata(args, files)
    if os.path.exists(args.cache_path) and not args.rebuild_cache:
        cache = torch.load(args.cache_path, map_location="cpu")
        if cache.get("metadata") == metadata:
            log(f"[缓存] 复用已有特征缓存: {args.cache_path}")
            return cache
        log("[缓存] 输入数据或配置已变化，重新生成特征缓存")

    trajectories = load_trajectories(
        files,
        only_success=args.only_success,
        success_threshold=args.success_threshold,
    )
    cache = build_feature_cache(trajectories, metadata, args)
    os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)
    torch.save(cache, args.cache_path)
    log(f"[缓存] 特征缓存已保存: {args.cache_path}")
    return cache


class ProgressFeatureDataset(Dataset):
    """Build per-sample model inputs relative to each trajectory origin."""

    def __init__(self, cache: Dict):
        self.cache = cache

    def __len__(self) -> int:
        return int(self.cache["states"].shape[0])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        cache = self.cache
        initial_state = cache["initial_states"][index]
        state_delta = (
            cache["states"][index] - initial_state - cache["state_mean"]
        ) / cache["state_std"]
        next_state_delta = (
            cache["next_states"][index] - initial_state - cache["state_mean"]
        ) / cache["state_std"]
        return {
            "side_delta": cache["side_features"][index]
            - cache["initial_side_features"][index],
            "wrist_delta": cache["wrist_features"][index]
            - cache["initial_wrist_features"][index],
            "state_delta": state_delta,
            "next_side_delta": cache["next_side_features"][index]
            - cache["initial_side_features"][index],
            "next_wrist_delta": cache["next_wrist_features"][index]
            - cache["initial_wrist_features"][index],
            "next_state_delta": next_state_delta,
            "progress": cache["progress"][index],
            "mc_return": cache["mc_returns"][index],
            "reward": cache["rewards"][index],
            "done": cache["dones"][index],
            "step_id": cache["step_ids"][index],
            "trajectory_length": cache["trajectory_lengths"][index],
        }


def compute_losses(
    model: ProgressHead,
    batch: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute progress, Monte Carlo return, and TD consistency losses."""
    prediction = model(
        batch["side_delta"].to(device),
        batch["wrist_delta"].to(device),
        batch["state_delta"].to(device),
    )
    progress_loss = F.mse_loss(prediction, batch["progress"].to(device))

    mc_error = (prediction - batch["mc_return"].to(device)).square()
    if args.mc_last_n > 0:
        mask = (batch["step_id"] >= batch["trajectory_length"] - args.mc_last_n).to(
            device
        )
        mc_loss = (
            mc_error[mask].mean() if torch.any(mask) else prediction.new_tensor(0.0)
        )
    else:
        mc_loss = mc_error.mean()

    with torch.no_grad():
        next_prediction = model(
            batch["next_side_delta"].to(device),
            batch["next_wrist_delta"].to(device),
            batch["next_state_delta"].to(device),
        )
        td_target = (
            batch["reward"].to(device)
            + args.gamma * (1.0 - batch["done"].to(device)) * next_prediction
        )
    td_loss = F.mse_loss(prediction, td_target)

    total_loss = (
        args.progress_loss_weight * progress_loss
        + args.mc_loss_weight * mc_loss
        + args.td_loss_weight * td_loss
    )
    return {
        "loss": total_loss,
        "progress_loss": progress_loss,
        "mc_loss": mc_loss,
        "td_loss": td_loss,
    }


def make_experiment_dir(output_dir: str) -> str:
    """Create a timestamped experiment directory without overwriting history."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"progress_reward_{timestamp}")
    suffix = 1
    while os.path.exists(path):
        path = os.path.join(output_dir, f"progress_reward_{timestamp}_{suffix}")
        suffix += 1
    os.makedirs(path)
    return path


def save_training_curves(history: Dict[str, List[float]], output_dir: str) -> None:
    """Save total and component loss curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["loss"], label="total")
    axes[0].set_title("Total Loss")
    axes[0].grid(alpha=0.3)
    axes[1].plot(history["progress_loss"], label="progress")
    axes[1].plot(history["mc_loss"], label="MC")
    axes[1].plot(history["td_loss"], label="TD")
    axes[1].set_title("Loss Components")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "training_curves.png"), dpi=120)
    plt.close(figure)


def train(args: argparse.Namespace, cache: Dict, output_dir: str) -> ProgressHead:
    """Train the progress head and save weights, statistics, and history."""
    device = torch.device(args.device)
    state_deltas = cache["states"] - cache["initial_states"]
    state_mean = state_deltas.mean(dim=0)
    state_std = state_deltas.std(dim=0, unbiased=False).clamp(min=1e-3)
    cache["state_mean"] = state_mean
    cache["state_std"] = state_std

    dataset = ProgressFeatureDataset(cache)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    model = ProgressHead(
        state_dim=int(state_mean.numel()),
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.05,
    )

    torch.save(
        {"mean": state_mean, "std": state_std},
        os.path.join(output_dir, "state_stats.pt"),
    )
    with open(
        os.path.join(output_dir, "model_config.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "architecture": ARCHITECTURE_NAME,
                "state_dim": int(state_mean.numel()),
                "hidden_dim": args.hidden_dim,
                "side_key": args.side_key,
                "wrist_key": args.wrist_key,
                "state_keys": args.state_keys,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    history = {key: [] for key in ("loss", "progress_loss", "mc_loss", "td_loss")}
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {key: 0.0 for key in history}
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            losses = compute_losses(model, batch, args, device)
            losses["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            for key in totals:
                totals[key] += float(losses[key].detach().cpu())

        scheduler.step()
        averages = {key: value / max(len(loader), 1) for key, value in totals.items()}
        for key, value in averages.items():
            history[key].append(value)

        if epoch == 1 or epoch % args.log_interval == 0 or epoch == args.epochs:
            log(
                f"[训练] epoch={epoch}/{args.epochs} "
                f"loss={averages['loss']:.6f} "
                f"progress={averages['progress_loss']:.6f} "
                f"mc={averages['mc_loss']:.6f} td={averages['td_loss']:.6f}"
            )
        if averages["loss"] < best_loss:
            best_loss = averages["loss"]
            torch.save(
                model.state_dict(), os.path.join(output_dir, "progress_model_best.pt")
            )

    torch.save(model.state_dict(), os.path.join(output_dir, "progress_model_final.pt"))
    with open(
        os.path.join(output_dir, "training_history.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(history, file, indent=2)
    save_training_curves(history, output_dir)
    log(f"[训练] 完成，最佳损失为 {best_loss:.6f}")
    return model


def parse_args() -> argparse.Namespace:
    """Parse data, model architecture, and loss configuration."""
    parser = argparse.ArgumentParser(description="训练任务进度奖励模型")
    parser.add_argument("--data_dir", required=True, help="训练轨迹 pickle 所在目录")
    parser.add_argument(
        "--pattern", default="*.pkl", help="相对于数据目录的 glob 表达式"
    )
    parser.add_argument("--output_dir", default="progress_reward_checkpoints")
    parser.add_argument("--cache_path", default=None, help="特征缓存路径")
    parser.add_argument(
        "--rebuild_cache", action="store_true", help="忽略已有缓存并重新提取特征"
    )

    parser.add_argument("--side_key", default="side_classifier", help="侧视图像字段名")
    parser.add_argument("--wrist_key", default="wrist_1", help="腕部图像字段名")
    parser.add_argument(
        "--state_keys",
        default="tcp_pose,tcp_vel,tcp_force,tcp_torque",
        help="状态为字典时的字段拼接顺序；扁平状态不使用该参数",
    )
    parser.add_argument(
        "--only_success", action="store_true", help="只保留末步奖励达到阈值的轨迹"
    )
    parser.add_argument("--success_threshold", type=float, default=1.0)
    parser.add_argument(
        "--use_recorded_rewards",
        action="store_true",
        help="使用数据内奖励，而不是强制末步奖励",
    )
    parser.add_argument("--terminal_reward", type=float, default=1.0)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--feature_batch_size", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--progress_loss_weight", type=float, default=1.0)
    parser.add_argument("--mc_loss_weight", type=float, default=0.1)
    parser.add_argument("--td_loss_weight", type=float, default=0.1)
    parser.add_argument("--mc_last_n", type=int, default=5)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.state_keys = tuple(
        key.strip() for key in args.state_keys.split(",") if key.strip()
    )
    return args


def main() -> None:
    """Run data discovery, feature caching, training, and result export."""
    args = parse_args()
    set_seed(args.seed)
    files = discover_data_files(args.data_dir, args.pattern)
    if args.cache_path is None:
        args.cache_path = os.path.join(args.output_dir, "feature_cache.pt")
    output_dir = make_experiment_dir(args.output_dir)
    with open(
        os.path.join(output_dir, "arguments.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(vars(args), file, ensure_ascii=False, indent=2)

    log(f"[主流程] 找到 {len(files)} 个数据文件")
    log(f"[主流程] 实验目录: {output_dir}")
    cache = load_or_build_cache(args, files)
    train(args, cache, output_dir)
    log(f"[主流程] 模型与训练记录已保存到 {output_dir}")


if __name__ == "__main__":
    main()
