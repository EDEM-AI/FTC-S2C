#!/usr/bin/env python3
"""Evaluate and visualize a trained task-progress reward model."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle

try:
    from examples.train_progress_reward import discover_data_files, load_trajectories
except ModuleNotFoundError:
    from train_progress_reward import discover_data_files, load_trajectories

from serl_launcher.networks.progress_reward import (
    ProgressRewardRunner,
    get_observation_image,
    image_to_pil,
)

RL_LABEL = 1
HUMAN_LABEL = 2
RL_COLOR = "#2980b9"
HUMAN_COLOR = "#27ae60"
REGRESSION_COLOR = "#e74c3c"
STAGNATION_COLOR = "#f39c12"


def log(message: str) -> None:
    """Print an evaluation message immediately."""
    print(message, flush=True)


def scalar(value, default: float = 0.0) -> float:
    """Convert a scalar or single-element array into a float."""
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    return float(array.reshape(-1)[-1])


def load_json(path: Path) -> Dict:
    """Load a JSON object when the file exists, otherwise return an empty mapping."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_device(requested: str) -> str:
    """Resolve the automatic device selection without trusting training-time hardware."""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {requested!r} was requested but CUDA is unavailable"
        )
    return requested


def parse_state_keys(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize comma-separated or sequence-based state keys."""
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(key.strip() for key in value.split(",") if key.strip())
    return tuple(value)


def resolve_configuration(args: argparse.Namespace) -> argparse.Namespace:
    """Fill evaluation defaults from the checkpoint's saved configuration."""
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory does not exist: {checkpoint_dir}"
        )

    model_config = load_json(checkpoint_dir / "model_config.json")
    training_args = load_json(checkpoint_dir / "arguments.json")
    args.checkpoint_dir = str(checkpoint_dir)
    args.model_path = args.model_path or str(checkpoint_dir / "progress_model_best.pt")
    args.stats_path = args.stats_path or str(checkpoint_dir / "state_stats.pt")
    args.data_dir = args.data_dir or training_args.get("data_dir")
    args.pattern = args.pattern or training_args.get("pattern", "*.pkl")
    args.side_key = args.side_key or model_config.get("side_key")
    args.wrist_key = args.wrist_key or model_config.get("wrist_key")
    args.state_keys = parse_state_keys(
        args.state_keys
        if args.state_keys is not None
        else model_config.get("state_keys")
    )
    args.device = resolve_device(args.device)
    args.output_dir = args.output_dir or str(checkpoint_dir / "evaluation_reverse")

    required = {
        "model_path": args.model_path,
        "stats_path": args.stats_path,
        "data_dir": args.data_dir,
        "side_key": args.side_key,
        "wrist_key": args.wrist_key,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing evaluation configuration: {', '.join(missing)}")
    for path_name in ("model_path", "stats_path"):
        if not os.path.isfile(getattr(args, path_name)):
            raise FileNotFoundError(
                f"{path_name} does not exist: {getattr(args, path_name)}"
            )
    return args


def transition_label(
    transition: Mapping,
    label_key: str,
    human_label_value: int,
) -> int:
    """Infer whether a transition came from the policy or human intervention."""
    if label_key in transition:
        return (
            HUMAN_LABEL
            if int(scalar(transition[label_key])) == human_label_value
            else RL_LABEL
        )
    for key in ("_was_intervened", "was_intervened", "intervened"):
        if bool(transition.get(key, False)):
            return HUMAN_LABEL
    return RL_LABEL


def trajectory_labels(
    trajectory: Sequence[Mapping],
    label_key: str,
    human_label_value: int,
) -> np.ndarray:
    """Build ``T+1`` control labels and inherit the final transition label."""
    labels = [
        transition_label(transition, label_key, human_label_value)
        for transition in trajectory
    ]
    labels.append(labels[-1])
    return np.asarray(labels, dtype=np.int32)


def trajectory_rewards(trajectory: Sequence[Mapping]) -> np.ndarray:
    """Build ``T+1`` rewards and inherit the final transition reward."""
    rewards = [scalar(transition.get("rewards"), 0.0) for transition in trajectory]
    rewards.append(rewards[-1])
    return np.asarray(rewards, dtype=np.float32)


def trajectory_observations(trajectory: Sequence[Mapping]) -> List[Mapping]:
    """Build the ``T+1`` observation sequence used by model inference."""
    observations = [transition["observations"] for transition in trajectory]
    observations.append(trajectory[-1]["next_observations"])
    return observations


def observation_frames(observations: Sequence[Mapping], key: str) -> np.ndarray:
    """Convert an observation image field into display-ready RGB frames."""
    return np.stack(
        [
            np.asarray(image_to_pil(get_observation_image(observation, key)))
            for observation in observations
        ],
        axis=0,
    )


def select_trajectories(
    trajectories: Sequence[Sequence[Mapping]],
    args: argparse.Namespace,
) -> List[Dict]:
    """Filter trajectories by success and policy-control ratio."""
    selected = []
    for source_index, trajectory in enumerate(trajectories):
        if not trajectory:
            continue
        rewards = trajectory_rewards(trajectory)
        success = bool(np.max(rewards) >= args.success_threshold)
        if args.only_success and not success:
            continue

        labels = trajectory_labels(
            trajectory,
            label_key=args.label_key,
            human_label_value=args.human_label_value,
        )
        rl_ratio = float(np.mean(labels[:-1] == RL_LABEL))
        if rl_ratio < args.min_rl_ratio:
            continue
        selected.append(
            {
                "source_index": source_index,
                "trajectory": trajectory,
                "labels": labels,
                "rewards": rewards,
                "success": success,
                "rl_ratio": rl_ratio,
            }
        )
        if len(selected) >= args.max_trajectories:
            break
    return selected


def detect_anomalies(
    predictions: np.ndarray,
    labels: np.ndarray,
    window_size: int = 4,
    regression_threshold: float = 0.045,
    stagnation_threshold: float = 0.001,
    detect_regression: bool = True,
    detect_stagnation: bool = False,
    recovery_steps: int = 3,
) -> List[Dict]:
    """Detect progress regression or stagnation with anchor-based recovery."""
    if not detect_regression and not detect_stagnation:
        return []
    if window_size < 1 or recovery_steps < 1:
        raise ValueError("window_size and recovery_steps must be positive")

    count = len(predictions)
    if count <= window_size:
        return []

    segments: List[Dict] = []
    start = 0
    while start < count - window_size:
        if labels[start] == HUMAN_LABEL:
            start += 1
            continue
        window_labels = labels[start : start + window_size + 1]
        if np.any(window_labels == HUMAN_LABEL):
            start += 1
            continue

        delta = float(predictions[start + window_size] - predictions[start])
        anomaly_type = None
        if detect_regression and delta < -regression_threshold:
            anomaly_type = "regression"
        elif detect_stagnation and abs(delta) < stagnation_threshold:
            anomaly_type = "stagnation"
        if anomaly_type is None:
            start += 1
            continue

        anchor = float(predictions[start])
        last_bad = start + window_size
        cursor = last_bad + 1
        consecutive_recovered = 0
        while cursor < count:
            if labels[cursor] == HUMAN_LABEL:
                break
            if predictions[cursor] >= anchor:
                consecutive_recovered += 1
                if consecutive_recovered >= recovery_steps:
                    break
            else:
                consecutive_recovered = 0
                last_bad = cursor
            cursor += 1

        segments.append(
            {
                "start": int(start),
                "end": int(last_bad),
                "type": anomaly_type,
                "delta_progress": float(predictions[last_bad] - predictions[start]),
                "duration": int(last_bad - start + 1),
            }
        )
        start = last_bad + 1
    return segments


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    rewards: np.ndarray,
    anomalies: Sequence[Mapping],
) -> Dict[str, float | int]:
    """Compute trajectory-level progress and control metrics."""
    linear_reference = np.linspace(0.0, 1.0, len(predictions), dtype=np.float32)
    errors = predictions - linear_reference
    deltas = np.diff(predictions)
    transition_count = max(len(predictions) - 1, 1)
    return {
        "num_transitions": int(len(predictions) - 1),
        "success": int(np.max(rewards) >= 1.0),
        "rl_ratio": float(np.mean(labels[:-1] == RL_LABEL)),
        "initial_progress": float(predictions[0]),
        "final_progress": float(predictions[-1]),
        "progress_gain": float(predictions[-1] - predictions[0]),
        "linear_mae": float(np.mean(np.abs(errors))),
        "linear_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "monotonic_violation_ratio": float(np.sum(deltas < 0.0) / transition_count),
        "anomaly_segments": int(len(anomalies)),
    }


def anomaly_color(anomaly_type: str) -> str:
    """Map anomaly types to stable visualization colors."""
    return REGRESSION_COLOR if anomaly_type == "regression" else STAGNATION_COLOR


def shade_control_regions(axis, labels: np.ndarray, transition_count: int) -> None:
    """Shade policy and human-control regions behind a progress plot."""
    for index in range(transition_count):
        color = "#e8f8f5" if labels[index] == HUMAN_LABEL else "#fef9e7"
        axis.axvspan(index - 0.5, index + 0.5, color=color, alpha=0.7, lw=0)


def shade_anomalies(axis, anomalies: Sequence[Mapping]) -> None:
    """Shade detected anomaly segments on a progress plot."""
    for anomaly in anomalies:
        axis.axvspan(
            anomaly["start"] - 0.5,
            anomaly["end"] + 0.5,
            color=anomaly_color(anomaly["type"]),
            alpha=0.2,
            lw=0,
            zorder=2,
        )


def plot_progress_axis(
    axis,
    predictions: np.ndarray,
    labels: np.ndarray,
    anomalies: Sequence[Mapping],
    current_step: int | None = None,
) -> None:
    """Draw the shared progress-curve visualization."""
    transition_count = len(predictions) - 1
    time_axis = np.arange(len(predictions))
    shade_control_regions(axis, labels, transition_count)
    shade_anomalies(axis, anomalies)

    for index in range(transition_count):
        color = HUMAN_COLOR if labels[index] == HUMAN_LABEL else RL_COLOR
        axis.plot(
            [index, index + 1],
            [predictions[index], predictions[index + 1]],
            color=color,
            lw=2.5,
        )
    axis.plot(
        time_axis,
        np.linspace(0.0, 1.0, len(predictions)),
        "--",
        color=REGRESSION_COLOR,
        lw=1.2,
        alpha=0.7,
        label="linear reference",
    )
    axis.plot(time_axis, predictions, ".", color="#34495e", markersize=4, alpha=0.5)
    if current_step is not None:
        axis.axvline(current_step, color=REGRESSION_COLOR, lw=1.5, ls="--", alpha=0.7)
        axis.plot(
            current_step,
            predictions[current_step],
            "o",
            color=HUMAN_COLOR if labels[current_step] == HUMAN_LABEL else RL_COLOR,
            markersize=11,
            markeredgecolor="white",
            markeredgewidth=2,
            zorder=6,
        )
    axis.set_xlim(-0.5, transition_count + 0.5)
    axis.set_ylim(-0.08, 1.12)
    axis.set_xlabel("Timestep")
    axis.set_ylabel("Predicted progress P(o, s)")
    axis.set_title("Progress Prediction")
    axis.grid(alpha=0.25)


def plot_trajectory_summary(
    trajectory_id: int,
    side_frames: np.ndarray,
    wrist_frames: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    anomalies: Sequence[Mapping],
    output_path: str,
) -> None:
    """Save a static summary with keyframes, progress, and control labels."""
    transition_count = len(predictions) - 1
    keyframe_count = 5
    keyframes = np.linspace(0, transition_count, keyframe_count).round().astype(int)
    num_rl = int(np.sum(labels[:-1] == RL_LABEL))
    num_human = int(np.sum(labels[:-1] == HUMAN_LABEL))

    figure = plt.figure(figsize=(4 * keyframe_count, 12), facecolor="white")
    grid = GridSpec(
        4,
        keyframe_count,
        height_ratios=[3, 3, 4, 1.2],
        hspace=0.35,
        wspace=0.08,
        left=0.05,
        right=0.97,
        top=0.92,
        bottom=0.04,
    )
    figure.suptitle(
        f"Trajectory {trajectory_id} | T={transition_count} | "
        f"RL={num_rl} | Human={num_human} | final={predictions[-1]:.3f}",
        fontsize=13,
        fontweight="bold",
    )

    for column, frame_index in enumerate(keyframes):
        for row, (frames, camera_name) in enumerate(
            ((side_frames, "Side Camera"), (wrist_frames, "Wrist Camera"))
        ):
            axis = figure.add_subplot(grid[row, column])
            axis.imshow(frames[frame_index])
            axis.set_title(f"{camera_name} t={frame_index}", fontsize=8)
            axis.axis("off")
            border_color = (
                HUMAN_COLOR if labels[frame_index] == HUMAN_LABEL else RL_COLOR
            )
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color(border_color)
                spine.set_linewidth(3)

    progress_axis = figure.add_subplot(grid[2, :])
    plot_progress_axis(progress_axis, predictions, labels, anomalies)
    legend_handles = [
        Patch(facecolor=RL_COLOR, label="RL control"),
        Patch(facecolor=HUMAN_COLOR, label="Human control"),
    ]
    for anomaly_type, label in (
        ("regression", "Regression"),
        ("stagnation", "Stagnation"),
    ):
        if any(anomaly["type"] == anomaly_type for anomaly in anomalies):
            legend_handles.append(
                Patch(facecolor=anomaly_color(anomaly_type), alpha=0.3, label=label)
            )
    progress_axis.legend(handles=legend_handles, loc="upper left", fontsize=9)

    control_axis = figure.add_subplot(grid[3, :])
    control_axis.set_xlim(-0.5, transition_count + 0.5)
    control_axis.set_ylim(0.0, 1.0)
    control_axis.set_yticks([])
    control_axis.set_xlabel("Timestep")
    control_axis.set_title("Control Type")
    for index in range(transition_count):
        color = HUMAN_COLOR if labels[index] == HUMAN_LABEL else RL_COLOR
        control_axis.add_patch(
            Rectangle((index - 0.5, 0.0), 1.0, 1.0, color=color, lw=0)
        )
    control_axis.legend(
        handles=[
            Patch(facecolor=RL_COLOR, label="RL"),
            Patch(facecolor=HUMAN_COLOR, label="Human"),
        ],
        loc="upper right",
        fontsize=9,
        ncol=2,
    )

    figure.savefig(output_path, dpi=120, facecolor="white")
    plt.close(figure)


def render_video_frame(
    trajectory_id: int,
    step: int,
    side_frames: np.ndarray,
    wrist_frames: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    anomalies: Sequence[Mapping],
    output_path: str,
    dpi: int,
) -> None:
    """Render one frame of the trajectory evaluation video."""
    transition_count = len(predictions) - 1
    control_name = "Human" if labels[step] == HUMAN_LABEL else "RL"
    control_color = HUMAN_COLOR if labels[step] == HUMAN_LABEL else RL_COLOR
    figure = plt.figure(figsize=(18, 6), dpi=dpi, facecolor="white")
    grid = GridSpec(
        2,
        3,
        height_ratios=[5, 1.2],
        width_ratios=[3, 3, 5],
        left=0.04,
        right=0.98,
        top=0.88,
        bottom=0.05,
        hspace=0.15,
        wspace=0.08,
    )
    figure.suptitle(
        f"Trajectory {trajectory_id} | t={step}/{transition_count} | "
        f"{control_name} | P(t)={predictions[step]:.4f}",
        fontsize=12,
        color=control_color,
        fontweight="bold",
    )

    for column, (frames, camera_name) in enumerate(
        ((side_frames, "Side Camera"), (wrist_frames, "Wrist Camera"))
    ):
        axis = figure.add_subplot(grid[0, column])
        axis.imshow(frames[step])
        axis.set_title(camera_name)
        axis.axis("off")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(control_color)
            spine.set_linewidth(4)

    progress_axis = figure.add_subplot(grid[0, 2])
    plot_progress_axis(progress_axis, predictions, labels, anomalies, current_step=step)

    control_axis = figure.add_subplot(grid[1, :2])
    control_axis.set_xlim(-0.5, transition_count + 0.5)
    control_axis.set_ylim(0.0, 1.0)
    control_axis.set_yticks([])
    control_axis.set_title("Control Type")
    for index in range(transition_count):
        color = HUMAN_COLOR if labels[index] == HUMAN_LABEL else RL_COLOR
        control_axis.add_patch(
            Rectangle((index - 0.5, 0.0), 1.0, 1.0, color=color, lw=0)
        )
    control_axis.axvline(step, color=REGRESSION_COLOR, lw=2, ls="--")

    text_axis = figure.add_subplot(grid[1, 2])
    text_axis.axis("off")
    active_anomaly = next(
        (
            anomaly
            for anomaly in anomalies
            if anomaly["start"] <= step <= anomaly["end"]
        ),
        None,
    )
    anomaly_text = f" | {active_anomaly['type'].upper()}" if active_anomaly else ""
    text_axis.text(
        0.5,
        0.5,
        f"t={step} | {control_name} | P={predictions[step]:.4f}{anomaly_text}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=(
            anomaly_color(active_anomaly["type"]) if active_anomaly else control_color
        ),
    )
    figure.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(figure)


def save_trajectory_video(
    trajectory_id: int,
    side_frames: np.ndarray,
    wrist_frames: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    anomalies: Sequence[Mapping],
    output_path: str,
    fps: int,
    dpi: int,
) -> None:
    """Render trajectory frames and encode them as H.264 MP4."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required when --save_video is enabled")

    with tempfile.TemporaryDirectory(prefix="progress_reward_video_") as frame_dir:
        for step in range(len(predictions)):
            render_video_frame(
                trajectory_id,
                step,
                side_frames,
                wrist_frames,
                labels,
                predictions,
                anomalies,
                os.path.join(frame_dir, f"frame_{step:05d}.png"),
                dpi,
            )
        command = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            os.path.join(frame_dir, "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            output_path,
        ]
        subprocess.run(command, check=True, capture_output=True)


def plot_all_progress_curves(results: Sequence[Mapping], output_path: str) -> None:
    """Save an overview of normalized progress curves for all trajectories."""
    figure, axis = plt.subplots(figsize=(10, 6))
    for result in results:
        predictions = result["predictions"]
        normalized_time = np.linspace(0.0, 1.0, len(predictions))
        axis.plot(normalized_time, predictions, alpha=0.45, lw=1.5)
    axis.plot(
        [0.0, 1.0], [0.0, 1.0], "--", color=REGRESSION_COLOR, label="linear reference"
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(-0.08, 1.12)
    axis.set_xlabel("Normalized timestep")
    axis.set_ylabel("Predicted progress P(o, s)")
    axis.set_title(f"Progress Curves ({len(results)} trajectories)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def aggregate_metrics(results: Sequence[Mapping]) -> Dict[str, float | int]:
    """Aggregate numeric trajectory metrics into a compact evaluation summary."""
    metric_keys = (
        "rl_ratio",
        "initial_progress",
        "final_progress",
        "progress_gain",
        "linear_mae",
        "linear_rmse",
        "monotonic_violation_ratio",
        "anomaly_segments",
    )
    aggregate: Dict[str, float | int] = {
        "num_trajectories": len(results),
        "num_successes": int(sum(result["metrics"]["success"] for result in results)),
    }
    for key in metric_keys:
        values = [float(result["metrics"][key]) for result in results]
        aggregate[f"mean_{key}"] = float(np.mean(values))
    return aggregate


def save_metrics_csv(results: Sequence[Mapping], output_path: str) -> None:
    """Save one row of evaluation metrics per trajectory."""
    fieldnames = ["trajectory_id", "source_index", *results[0]["metrics"].keys()]
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "trajectory_id": result["trajectory_id"],
                    "source_index": result["source_index"],
                    **result["metrics"],
                }
            )


def evaluate(args: argparse.Namespace) -> List[Dict]:
    """Run inference, metrics, anomaly detection, and visualization."""
    files = discover_data_files(args.data_dir, args.pattern)
    trajectories = load_trajectories(files, only_success=False, success_threshold=0.0)
    selected = select_trajectories(trajectories, args)
    if not selected:
        raise ValueError("No trajectories matched the evaluation filters")
    log(f"[eval] selected {len(selected)} of {len(trajectories)} trajectories")

    runner = ProgressRewardRunner(
        model_path=args.model_path,
        stats_path=args.stats_path,
        side_key=args.side_key,
        wrist_key=args.wrist_key,
        state_keys=args.state_keys,
        device=args.device,
        batch_size=args.feature_batch_size,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    results = []
    for trajectory_id, item in enumerate(selected):
        trajectory = item["trajectory"]
        observations = trajectory_observations(trajectory)
        side_frames = observation_frames(observations, args.side_key)
        wrist_frames = observation_frames(observations, args.wrist_key)
        predictions = runner.infer_episode(trajectory)
        anomalies = detect_anomalies(
            predictions,
            item["labels"],
            window_size=args.anomaly_window,
            regression_threshold=args.regression_threshold,
            stagnation_threshold=args.stagnation_threshold,
            detect_regression=args.detect_regression,
            detect_stagnation=args.detect_stagnation,
            recovery_steps=args.recovery_steps,
        )
        metrics = compute_metrics(
            predictions, item["labels"], item["rewards"], anomalies
        )
        metrics["success"] = int(item["success"])
        metrics["rl_ratio"] = item["rl_ratio"]

        stem = f"trajectory_{trajectory_id:03d}"
        plot_trajectory_summary(
            trajectory_id,
            side_frames,
            wrist_frames,
            item["labels"],
            predictions,
            anomalies,
            os.path.join(args.output_dir, f"{stem}.png"),
        )
        np.savez_compressed(
            os.path.join(args.output_dir, f"{stem}_predictions.npz"),
            predictions=predictions,
            labels=item["labels"],
            rewards=item["rewards"],
        )
        if args.save_video:
            save_trajectory_video(
                trajectory_id,
                side_frames,
                wrist_frames,
                item["labels"],
                predictions,
                anomalies,
                os.path.join(args.output_dir, f"{stem}.mp4"),
                fps=args.video_fps,
                dpi=args.video_dpi,
            )

        result = {
            "trajectory_id": trajectory_id,
            "source_index": item["source_index"],
            "metrics": metrics,
            "anomalies": anomalies,
            "predictions": predictions,
        }
        results.append(result)
        log(
            f"[eval] {stem}: T={metrics['num_transitions']} "
            f"RL={metrics['rl_ratio']:.1%} final={metrics['final_progress']:.3f} "
            f"MAE={metrics['linear_mae']:.3f} anomalies={len(anomalies)}"
        )
    return results


def parse_args() -> argparse.Namespace:
    """Parse checkpoint, data, anomaly, and visualization options."""
    parser = argparse.ArgumentParser(
        description="Evaluate a task-progress reward model"
    )
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--stats_path", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--pattern", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--side_key", default=None)
    parser.add_argument("--wrist_key", default=None)
    parser.add_argument("--state_keys", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature_batch_size", type=int, default=32)

    parser.add_argument("--max_trajectories", type=int, default=50)
    parser.add_argument(
        "--only_success", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--success_threshold", type=float, default=1.0)
    parser.add_argument("--min_rl_ratio", type=float, default=0.0)
    parser.add_argument("--label_key", default="labels")
    parser.add_argument("--human_label_value", type=int, default=2)

    parser.add_argument("--anomaly_window", type=int, default=4)
    parser.add_argument("--regression_threshold", type=float, default=0.045)
    parser.add_argument("--stagnation_threshold", type=float, default=0.001)
    parser.add_argument(
        "--detect_regression", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--detect_stagnation", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--recovery_steps", type=int, default=3)

    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--video_fps", type=int, default=5)
    parser.add_argument("--video_dpi", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    """Resolve configuration, run evaluation, and save aggregate artifacts."""
    args = resolve_configuration(parse_args())
    log(f"[eval] checkpoint: {args.checkpoint_dir}")
    log(f"[eval] data: {args.data_dir} ({args.pattern})")
    log(f"[eval] output: {args.output_dir}")
    results = evaluate(args)

    plot_all_progress_curves(
        results,
        os.path.join(args.output_dir, "progress_curves.png"),
    )
    save_metrics_csv(results, os.path.join(args.output_dir, "evaluation_metrics.csv"))
    serializable_results = [
        {
            "trajectory_id": result["trajectory_id"],
            "source_index": result["source_index"],
            "metrics": result["metrics"],
            "anomalies": result["anomalies"],
        }
        for result in results
    ]
    summary = {
        "configuration": {
            "checkpoint_dir": args.checkpoint_dir,
            "model_path": args.model_path,
            "stats_path": args.stats_path,
            "data_dir": args.data_dir,
            "pattern": args.pattern,
            "side_key": args.side_key,
            "wrist_key": args.wrist_key,
            "state_keys": list(args.state_keys),
            "device": args.device,
        },
        "aggregate": aggregate_metrics(results),
        "trajectories": serializable_results,
    }
    with open(
        os.path.join(args.output_dir, "evaluation_summary.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    log(f"[eval] completed: {args.output_dir}")


if __name__ == "__main__":
    main()
