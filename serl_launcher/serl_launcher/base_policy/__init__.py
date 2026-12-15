import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "third_party/configs"
POLICY_CONFIGS = {
    "act": CONFIGS / "base_policy_act.json",
    "diffusion_policy": CONFIGS / "base_policy_diffusion.json",
}
CAMERAS = ("wrist_1", "wrist_2")


def state_with_gripper(state):
    state = np.asarray(state, dtype=np.float32)
    if state.shape[-1] == 18:
        return np.concatenate((np.zeros_like(state[..., :1]), state), axis=-1)
    return state


def prepare_base_policy_observation(observation):
    inputs = {"robot_state": torch.from_numpy(state_with_gripper(observation["state"]))}
    for index, camera in enumerate(CAMERAS):
        image = torch.from_numpy(observation[camera]).permute(0, 3, 1, 2)
        inputs[f"camera_{index}"] = image.float() / 255.0
    return inputs


def policy_backend(kind):
    if kind == "act":
        from . import act

        return act
    if kind == "diffusion_policy":
        from . import diffusion

        return diffusion
    raise ValueError(kind)


def create_base_policy(kind, config_path=None):
    config = json.loads((ROOT / (config_path or POLICY_CONFIGS[kind])).read_text())
    device = config["device"]
    checkpoint = torch.load(ROOT / config["checkpoint"], map_location="cpu", weights_only=True)
    policy = policy_backend(kind).build_policy(checkpoint["config"])
    policy.load_state_dict(checkpoint["model"])
    policy.to(device).eval()

    @torch.inference_mode()
    def predict(observation):
        inputs = prepare_base_policy_observation(observation)
        batch = {key: value.unsqueeze(0).to(device) for key, value in inputs.items()}
        chunk = policy.predict_action(batch)["action"]
        return chunk[0, 0].clamp(-1, 1).cpu().numpy()

    return predict


def add_base_and_residual_actions(transitions, policy, residual_coef):
    base = None
    for transition in transitions:
        for key in ("observations", "next_observations"):
            transition[key]["state"] = state_with_gripper(transition[key]["state"])
        if base is None:
            base = policy(transition["observations"])[:6]
        action = np.asarray(transition["actions"], dtype=np.float32)[:6]
        transition["actions"] = action
        transition["base_actions"] = base
        transition["residual_actions"] = (action - base) / residual_coef
        if transition["dones"]:
            transition["next_base_actions"] = np.zeros_like(base)
            base = None
        else:
            base = policy(transition["next_observations"])[:6]
            transition["next_base_actions"] = base
