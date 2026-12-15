import sys

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from . import ROOT

sys.path.insert(0, str(ROOT / "third_party/diffusion_policy"))
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy


def build_policy(config, train_data=None):
    options = config["policy"].copy()
    scheduler = DDPMScheduler(**options.pop("noise_scheduler"))
    policy = DiffusionUnetHybridImagePolicy(noise_scheduler=scheduler, **options)
    if train_data is not None:
        states, actions = train_data
        normalizer = LinearNormalizer()
        normalizer.fit({"robot_state": states, "action": actions})
        for camera in ("camera_0", "camera_1"):
            normalizer[camera] = get_image_range_normalizer()
        policy.set_normalizer(normalizer)
    return policy
