from abc import abstractmethod
from typing import List, Optional


class DefaultTrainingConfig:
    """Default training configuration."""

    agent: str = "drq"
    max_traj_length: int = 100  # 100
    batch_size: int = 256  # 256
    cta_ratio: int = 2
    discount: float = 0.97

    max_steps: int = 1000000
    replay_buffer_capacity: int = 200000  # 200000

    random_steps: int = 0
    training_starts: int = 100  # 100
    steps_per_update: int = 50  # 50

    log_period: int = 10
    eval_period: int = 2000  # 2000

    # "resnet" for ResNet10 from scratch and "resnet-pretrained" for frozen ResNet10 with pretrained weights
    encoder_type: str = "resnet-pretrained"
    demo_path: str = None
    checkpoint_period: int = 0
    buffer_period: int = 0

    eval_checkpoint_step: int = 0
    eval_n_trajs: int = 5

    image_keys: List[str] = None
    classifier_keys: List[str] = None
    proprio_keys: List[str] = None

    # "single-arm-learned-gripper", "dual-arm-learned-gripper" for with learned gripper,
    # "single-arm-fixed-gripper", "dual-arm-fixed-gripper" for without learned gripper (i.e. pregrasped)
    setup_mode: str = "single-arm-fixed-gripper"

    # Optional task-progress shaping. When enabled, the environment reward is
    # progress(obs) + 10 on success; otherwise it remains the sparse 0/1 reward.
    use_dense_reward: bool = False
    progress_reward_model_path: Optional[str] = None
    progress_reward_stats_path: Optional[str] = None
    progress_reward_device: str = "cpu"

    def get_reward_wrapper_kwargs(self):
        """Build the shared dense-reward arguments for reward wrappers."""
        if self.use_dense_reward and not self.image_keys:
            raise ValueError("image_keys is required when use_dense_reward=True")

        image_keys = self.image_keys or []
        side_key = image_keys[0] if image_keys else None
        wrist_key = image_keys[1] if len(image_keys) > 1 else side_key
        return {
            "use_dense_reward": self.use_dense_reward,
            "progress_model_path": self.progress_reward_model_path,
            "progress_stats_path": self.progress_reward_stats_path,
            "progress_side_key": side_key,
            "progress_wrist_key": wrist_key,
            "progress_state_keys": self.proprio_keys,
            "progress_device": self.progress_reward_device,
        }

    @abstractmethod
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        raise NotImplementedError

    @abstractmethod
    def process_demos(self, demo):
        raise NotImplementedError
