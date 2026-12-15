import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from serl_launcher.base_policy import (
    CONFIGS, POLICY_CONFIGS, ROOT, policy_backend, prepare_base_policy_observation,
    state_with_gripper,
)


def load_episodes(paths):
    episodes = []
    for path in paths:
        with path.open("rb") as stream:
            transitions = pickle.load(stream)
        observations, actions = [], []
        for transition in transitions:
            obs = transition["observations"]
            obs["state"] = state_with_gripper(obs["state"])
            observations.append(obs)
            action = np.asarray(transition["actions"], dtype=np.float32)
            if action.shape[-1] == 6:
                action = np.pad(action, (0, 1))
            actions.append(action)
            if transition["dones"]:
                episodes.append((observations, np.asarray(actions, dtype=np.float32)))
                observations, actions = [], []
    return episodes


def split_episodes(paths, augmented_paths, seed):
    episodes = load_episodes(paths)
    order = np.random.default_rng(seed).permutation(len(episodes))
    split = max(1, round(len(episodes) * 0.1))
    train = [episodes[index] for index in order[split:]]
    validation = [episodes[index] for index in order[:split]]
    if augmented_paths:
        augmented = load_episodes(augmented_paths)
        train.extend(augmented[index] for index in order[split:])
    return train, validation


class DemoDataset(Dataset):
    def __init__(self, episodes, horizon):
        self.episodes = episodes
        self.offsets = np.arange(horizon)
        self.indices = [
            (episode, step)
            for episode, (_, actions) in enumerate(episodes)
            for step in range(len(actions))
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode, step = self.indices[index]
        observations, actions = self.episodes[episode]
        indices = step + self.offsets
        return {
            "obs": prepare_base_policy_observation(observations[step]),
            "action": actions[indices.clip(max=len(actions) - 1)],
            "is_pad": indices >= len(actions),
        }


def run_epoch(policy, loader, device, optimizer=None, ema=None):
    training = optimizer is not None
    policy.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch["obs"] = {key: value.to(device) for key, value in batch["obs"].items()}
            batch["action"] = batch["action"].to(device)
            batch["is_pad"] = batch["is_pad"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = policy.compute_loss(batch)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                if ema is not None:
                    ema.step(policy)
            total += loss.item() * len(batch["action"])
    return total / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_policy", choices=POLICY_CONFIGS, required=True)
    parser.add_argument("--demo_path", type=Path, nargs="+", required=True)
    parser.add_argument("--augmented_demo_path", type=Path, nargs="+", help="Augmented copies in --demo_path order.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    kind = args.base_policy
    config = json.loads((args.config or CONFIGS / f"{kind}_train.json").read_text())
    output = args.output_dir or ROOT / "base_policy_checkpoints" / kind
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    train, validation = split_episodes(args.demo_path, args.augmented_demo_path, args.seed)
    states = np.concatenate([obs["state"] for observations, _ in train for obs in observations])
    actions = np.concatenate([actions for _, actions in train])
    backend = policy_backend(kind)
    policy = backend.build_policy(config, (states, actions)).to(args.device)
    ema = None
    if kind == "act":
        horizon = config["chunk_size"]
        optimizer = torch.optim.AdamW(policy.parameters(), lr=config["lr"], weight_decay=1e-4)
    else:
        from diffusion_policy.model.diffusion.ema_model import EMAModel

        horizon = policy.horizon
        ema = EMAModel(copy.deepcopy(policy), power=0.75)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=config["lr"], betas=(0.95, 0.999), weight_decay=1e-6)

    train_loader = DataLoader(DemoDataset(train, horizon), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(DemoDataset(validation, horizon), batch_size=args.batch_size)
    best = float("inf")
    for epoch in range(args.epochs):
        train_loss = run_epoch(policy, train_loader, args.device, optimizer, ema)
        eval_policy = ema.averaged_model if ema else policy
        val_loss = run_epoch(eval_policy, val_loader, args.device)
        print(f"epoch {epoch + 1}: train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"config": config, "model": eval_policy.state_dict()}, output / "best.pt")


if __name__ == "__main__":
    main()
