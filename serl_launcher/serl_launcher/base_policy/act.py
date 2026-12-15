import sys
from types import SimpleNamespace

import torch
from torch import nn
from torchvision.transforms.functional import normalize

from . import ROOT

sys.path.insert(0, str(ROOT / "third_party/act"))
from detr.models.detr_vae import build


class ACTPolicy(nn.Module):
    def __init__(self, config, training):
        super().__init__()
        args = SimpleNamespace(
            **config, num_queries=config["chunk_size"], masks=False,
            dilation=False, position_embedding="sine",
        )
        args.pretrained = training and config["pretrained"]
        self.model = build(args)
        self.kl_weight = config["kl_weight"]
        for name in ("state", "action"):
            self.register_buffer(f"{name}_mean", torch.zeros(config[f"{name}_dim"]))
            self.register_buffer(f"{name}_std", torch.ones(config[f"{name}_dim"]))

    def inputs(self, obs):
        state = (obs["robot_state"][:, 0] - self.state_mean) / self.state_std
        images = torch.cat([obs["camera_0"], obs["camera_1"]], dim=1)
        return state, normalize(images, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def predict_action(self, obs):
        chunk, _, _ = self.model(*self.inputs(obs), None)
        return {"action": chunk * self.action_std + self.action_mean}

    def compute_loss(self, batch):
        padding = batch["is_pad"]
        target = (batch["action"] - self.action_mean) / self.action_std
        predicted, _, (mean, logvar) = self.model(
            *self.inputs(batch["obs"]), None, target, padding
        )
        reconstruction = (predicted - target)[~padding].abs().mean()
        kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(dim=1).mean()
        return reconstruction + self.kl_weight * kl


def build_policy(config, train_data=None):
    policy = ACTPolicy(config, training=train_data is not None)
    if train_data is not None:
        states, actions = train_data
        policy.state_mean = torch.from_numpy(states.mean(axis=0))
        policy.state_std = torch.from_numpy(states.std(axis=0).clip(min=0.01))
        policy.action_mean = torch.from_numpy(actions.mean(axis=0))
        policy.action_std = torch.from_numpy(actions.std(axis=0).clip(min=0.01))
    return policy
