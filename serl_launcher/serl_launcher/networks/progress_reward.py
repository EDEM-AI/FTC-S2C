"""Task-progress reward model based on vision and robot state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

FEATURE_DIM = 512
ARCHITECTURE_NAME = "projected_residual_mlp_v2"


_RESNET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


class ResNetExtractor(nn.Module):
    """Frozen ResNet-18 without its classifier, producing 512-D features."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feature = nn.Sequential(*list(backbone.children())[:-1])
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, 3, H, W)`` images into ``(B, 512)`` features."""
        return self.feature(images).flatten(1)


class ResidualMLPBlock(nn.Module):
    """Pre-normalized residual block for compact multimodal features."""

    def __init__(self, dimension: int, dropout_rate: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, dimension),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dimension, dimension),
            nn.Dropout(dropout_rate),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the residual transformation without changing feature width."""
        return inputs + self.block(inputs)


class ProgressHead(nn.Module):
    """Predict task progress with projected modality branches and residual fusion."""

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 128,
        state_encoding_dim: int = 64,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if hidden_dim < 2:
            raise ValueError("hidden_dim must be at least 2")

        self.side_projection = nn.Sequential(
            nn.LayerNorm(FEATURE_DIM),
            nn.Linear(FEATURE_DIM, hidden_dim),
            nn.GELU(),
        )
        self.wrist_projection = nn.Sequential(
            nn.LayerNorm(FEATURE_DIM),
            nn.Linear(FEATURE_DIM, hidden_dim),
            nn.GELU(),
        )
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, state_encoding_dim),
            nn.GELU(),
        )

        fusion_dim = 2 * hidden_dim
        self.fusion_projection = nn.Sequential(
            nn.Linear(2 * hidden_dim + state_encoding_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.fusion_block = ResidualMLPBlock(fusion_dim, dropout_rate)
        self.output_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        side_delta: torch.Tensor,
        wrist_delta: torch.Tensor,
        state_delta: torch.Tensor,
    ) -> torch.Tensor:
        """Return progress values with shape ``(B,)`` in the range ``[0, 1]``."""
        encoded_side = self.side_projection(side_delta)
        encoded_wrist = self.wrist_projection(wrist_delta)
        encoded_state = self.state_encoder(state_delta)
        fused = torch.cat([encoded_side, encoded_wrist, encoded_state], dim=-1)
        fused = self.fusion_projection(fused)
        fused = self.fusion_block(fused)
        return self.output_head(fused).squeeze(-1)


def image_to_pil(image: np.ndarray) -> Image.Image:
    """Convert a single frame or temporal image array into an RGB image."""
    array = np.asarray(image)
    if array.ndim == 4:
        array = array[-1]
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"图像形状必须为 (H, W, 3) 或 (T, H, W, 3)，实际为 {array.shape}"
        )
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def get_observation_image(observation: Mapping, key: str) -> np.ndarray:
    """Read image fields stored either at the top level or under ``images``."""
    if key in observation:
        return np.asarray(observation[key])
    images = observation.get("images")
    if isinstance(images, Mapping) and key in images:
        return np.asarray(images[key])
    raise KeyError(f"观测中找不到图像字段 {key!r}")


def _latest_vector(value: np.ndarray) -> np.ndarray:
    """Convert a state field into a flat vector for its latest frame."""
    array = np.asarray(value, dtype=np.float32)
    if array.ndim > 1:
        array = array[-1]
    return array.reshape(-1)


def get_observation_state(
    observation: Mapping,
    state_keys: Sequence[str] | None = None,
) -> np.ndarray:
    """Read a flat state or concatenate mapping fields in the requested order."""
    if "state" not in observation:
        raise KeyError("观测中找不到 'state' 字段")
    state = observation["state"]
    if not isinstance(state, Mapping):
        return _latest_vector(state)

    keys = list(state_keys or state.keys())
    missing = [key for key in keys if key not in state]
    if missing:
        raise KeyError(f"状态中缺少字段: {missing}")
    return np.concatenate([_latest_vector(state[key]) for key in keys], axis=0)


def transform_images(images: Sequence[Image.Image]) -> torch.Tensor:
    """Apply preprocessing that matches the ImageNet-pretrained ResNet-18."""
    return torch.stack([_RESNET_TRANSFORM(image) for image in images])


def _load_torch_file(path: str | os.PathLike, map_location: str):
    """Load weights safely across PyTorch versions with different arguments."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def infer_head_shape(state_dict: Mapping[str, torch.Tensor]) -> Tuple[int, int]:
    """Infer state and hidden dimensions from checkpoint tensor shapes."""
    try:
        state_dim = int(state_dict["state_encoder.1.weight"].shape[1])
        hidden_dim = int(state_dict["side_projection.1.weight"].shape[0])
    except (KeyError, IndexError) as exc:
        raise ValueError(
            f"Checkpoint is not compatible with {ARCHITECTURE_NAME}; retrain the model"
        ) from exc
    return state_dim, hidden_dim


class ProgressRewardRunner:
    """Load a progress model and run inference on trajectories or observations."""

    def __init__(
        self,
        model_path: str,
        stats_path: str | None = None,
        side_key: str = "side_classifier",
        wrist_key: str = "wrist_1",
        state_keys: Sequence[str] | None = None,
        device: str = "cpu",
        batch_size: int = 32,
        pretrained_backbone: bool = True,
    ):
        self.device = torch.device(device)
        self.side_key = side_key
        self.wrist_key = wrist_key
        self.state_keys = tuple(state_keys or ())
        self.batch_size = batch_size

        loaded = _load_torch_file(model_path, map_location=str(self.device))
        state_dict = (
            loaded.get("model_state_dict", loaded)
            if isinstance(loaded, dict)
            else loaded
        )
        state_dim, hidden_dim = infer_head_shape(state_dict)
        self.model = ProgressHead(state_dim=state_dim, hidden_dim=hidden_dim).to(
            self.device
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

        if stats_path is None:
            stats_path = str(Path(model_path).with_name("state_stats.pt"))
        stats = _load_torch_file(stats_path, map_location="cpu")
        self.state_mean = torch.as_tensor(stats["mean"], dtype=torch.float32)
        self.state_std = torch.as_tensor(stats["std"], dtype=torch.float32)
        if self.state_mean.numel() != state_dim:
            raise ValueError(
                f"状态统计维度 {self.state_mean.numel()} 与模型输入维度 {state_dim} 不一致"
            )

        self.extractor = (
            ResNetExtractor(pretrained=pretrained_backbone).to(self.device).eval()
        )
        self._initial_observation: Mapping | None = None

    def reset(self, initial_observation: Mapping | None = None) -> None:
        """Clear the previous initial frame and optionally set a new one."""
        self._initial_observation = initial_observation

    @torch.no_grad()
    def _extract_features(self, images: List[Image.Image]) -> torch.Tensor:
        """Extract image features in batches and return a CPU tensor."""
        features = []
        for start in range(0, len(images), self.batch_size):
            batch = transform_images(images[start : start + self.batch_size]).to(
                self.device
            )
            features.append(self.extractor(batch).cpu())
        return torch.cat(features, dim=0)

    @torch.no_grad()
    def infer_observations(self, observations: Sequence[Mapping]) -> np.ndarray:
        """Predict a sequence in batches relative to its first observation."""
        if not observations:
            return np.empty((0,), dtype=np.float32)

        side_images = [
            image_to_pil(get_observation_image(obs, self.side_key))
            for obs in observations
        ]
        wrist_images = [
            image_to_pil(get_observation_image(obs, self.wrist_key))
            for obs in observations
        ]
        states = np.stack(
            [get_observation_state(obs, self.state_keys) for obs in observations],
            axis=0,
        )

        side_features = self._extract_features(side_images)
        wrist_features = self._extract_features(wrist_images)
        side_delta = (side_features - side_features[0:1]).to(self.device)
        wrist_delta = (wrist_features - wrist_features[0:1]).to(self.device)
        state_tensor = torch.as_tensor(states, dtype=torch.float32)
        state_delta = (
            state_tensor - state_tensor[0:1] - self.state_mean
        ) / self.state_std

        return (
            self.model(
                side_delta,
                wrist_delta,
                state_delta.to(self.device),
            )
            .cpu()
            .numpy()
        )

    def infer_episode(self, transitions: Sequence[Mapping]) -> np.ndarray:
        """Predict ``T+1`` progress values for a sequence of transitions."""
        if not transitions:
            return np.empty((0,), dtype=np.float32)
        observations = [transition["observations"] for transition in transitions]
        observations.append(transitions[-1]["next_observations"])
        return self.infer_observations(observations)

    def predict(self, observation: Mapping) -> float:
        """Predict online and use the first observation as the trajectory origin."""
        if self._initial_observation is None:
            self._initial_observation = observation
        predictions = self.infer_observations([self._initial_observation, observation])
        return float(predictions[-1])


__all__ = [
    "ARCHITECTURE_NAME",
    "FEATURE_DIM",
    "ProgressHead",
    "ProgressRewardRunner",
    "ResidualMLPBlock",
    "ResNetExtractor",
    "get_observation_image",
    "get_observation_state",
    "image_to_pil",
    "infer_head_shape",
    "transform_images",
]
