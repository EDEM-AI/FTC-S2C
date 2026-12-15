import glob
import os
import cv2
import pickle as pkl
import jax
from jax import numpy as jnp
import flax.linen as nn
from flax.training import checkpoints
import numpy as np
import optax
from tqdm import tqdm
from absl import app, flags
from agile_control import SimpleRobotController
from serl_launcher.data.data_store import ReplayBuffer
from serl_launcher.utils.train_utils import concat_batches
from serl_launcher.vision.data_augmentations import (
    batched_random_crop,
    batched_random_brightness,
    batched_random_color_lighting,
)
from serl_launcher.networks.reward_classifier import create_classifier
import matplotlib.pyplot as plt
from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT2", "choose ROBOT1(left) or ROBOT2(right)")
flags.DEFINE_string(
    "exp_name", "agile_hardware", "Name of experiment corresponding to folder."
)
flags.DEFINE_integer("num_epochs", 500, "Number of training epochs.")
flags.DEFINE_integer("batch_size", 512, "Batch size.")


def _prep_transition(trans):
    # trans['observations']['side_classifier'] = np.expand_dims(
    #     trans['observations']['images']['side_classifier'], axis=0
    # )
    trans["observations"]["side_classifier"] = trans["observations"]["images"][
        "side_classifier"
    ]
    # trans['observations']['side_policy'] = trans['observations']['images']['side_policy']
    trans["observations"]["wrist_1"] = trans["observations"]["images"]["wrist_1"]
    trans["observations"]["wrist_2"] = trans["observations"]["images"]["wrist_2"]

    del trans["observations"]["images"]
    temp = np.concatenate(
        [
            trans["observations"]["state"]["tcp_pose"],
            trans["observations"]["state"]["tcp_vel"],
            # trans['observations']['state']['dof_pos'],
            # trans['observations']['state']['dof_vel'],
            trans["observations"]["state"]["tcp_force"],
            trans["observations"]["state"]["tcp_torque"],
        ],
        axis=1,
    )
    trans["observations"]["state"] = temp
    trans["next_observations"]["side_classifier"] = trans["next_observations"][
        "images"
    ]["side_classifier"]
    # trans['next_observations']['side_policy'] = trans['next_observations']['images']['side_policy']
    trans["next_observations"]["wrist_1"] = trans["next_observations"]["images"][
        "wrist_1"
    ]
    trans["next_observations"]["wrist_2"] = trans["next_observations"]["images"][
        "wrist_2"
    ]
    temp2 = np.concatenate(
        [
            trans["next_observations"]["state"]["tcp_pose"],
            trans["next_observations"]["state"]["tcp_vel"],
            # trans['next_observations']['state']['dof_pos'],
            # trans['next_observations']['state']['dof_vel'],
            trans["next_observations"]["state"]["tcp_force"],
            trans["next_observations"]["state"]["tcp_torque"],
        ],
        axis=1,
    )
    trans["next_observations"]["state"] = temp2

    del trans["next_observations"]["images"]
    return trans


def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(
        fake_env=True, save_video=False, classifier=False, controller=None
    )

    devices = jax.local_devices()
    sharding = jax.sharding.PositionalSharding(devices)

    # Create buffer for positive transitions
    pos_buffer = ReplayBuffer(
        env.observation_space,
        env.action_space,
        capacity=20000,
        include_label=True,
    )
    os.chdir("/home/dexforce/real-world-rl/datasets/")
    success_paths = glob.glob(
        os.path.join(
            os.getcwd(),
            "hardware_insert_task2/train_reward_success_data",
            "success_data*.pkl",
        )
    )
    for path in success_paths:
        success_data = pkl.load(open(path, "rb"))
        for trans in success_data:
            trans = _prep_transition(trans)
            trans["labels"] = 1
            # trans["labels"] = trans['rewards']
            trans["actions"] = env.action_space.sample()
            pos_buffer.insert(trans)

    pos_iterator = pos_buffer.get_iterator(
        sample_args={"batch_size": FLAGS.batch_size // 2},
        device=sharding.replicate(),
    )

    neg_buffer = ReplayBuffer(
        env.observation_space,
        env.action_space,
        capacity=50000,
        include_label=True,
    )

    failure_paths = glob.glob(
        os.path.join(
            os.getcwd(),
            "hardware_insert_task2/train_reward_failure_data",
            "*success_data*.pkl",
        )
    )
    for path in failure_paths:
        failure_data = pkl.load(open(path, "rb"))
        for trans in failure_data:
            trans = _prep_transition(trans)
            trans["labels"] = 0
            trans["actions"] = env.action_space.sample()
            neg_buffer.insert(trans)

    neg_iterator = neg_buffer.get_iterator(
        sample_args={"batch_size": FLAGS.batch_size // 2},
        device=sharding.replicate(),
    )

    print(f"failed buffer size: {len(neg_buffer)}")
    print(f"success buffer size: {len(pos_buffer)}")

    rng = jax.random.PRNGKey(0)
    rng, key = jax.random.split(rng)
    pos_sample = next(pos_iterator)
    neg_sample = next(neg_iterator)
    sample = concat_batches(pos_sample, neg_sample, axis=0)

    rng, key = jax.random.split(rng)
    classifier = create_classifier(
        key,
        sample["observations"],
        config.classifier_keys,
    )

    def data_augmentation_fn(rng, observations):
        for pixel_key in config.classifier_keys:
            # Split rng for different augmentations
            rng_crop, rng_brightness, rng_lighting = jax.random.split(rng, 3)

            # Apply augmentations sequentially (not overwriting)
            img = observations[pixel_key]

            # Random crop
            img = batched_random_crop(img, rng_crop, padding=4, num_batch_dims=2)

            # Random brightness
            img = batched_random_brightness(
                img, rng_brightness, brightness_range=(1.0, 1.6), num_batch_dims=2
            )

            # Random color lighting
            # img = batched_random_color_lighting(
            #     img, rng_lighting, num_batch_dims=2
            # )

            # Update observations
            observations = observations.copy(add_or_replace={pixel_key: img})

            # print(type(observations[pixel_key]))
            # img_tensor = observations[pixel_key]  # (512, 1, 128, 128, 3)

            # img = np.array(img_tensor[0, 0])
            # print(f"Image shape: {img.shape}")
            # print(f"Image dtype: {img.dtype}")

            # if img.dtype == np.float32 or img.dtype == np.float64:
            #     # 假设范围是 [0, 1]
            #     if img.max() <= 1.0:
            #         img = (img * 255).astype(np.uint8)
            #     else:
            #         # 范围可能是 [-1, 1] 或其他
            #         img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
            # elif img.dtype != np.uint8:
            #     img = img.astype(np.uint8)

            # 转换颜色通道（如果需要）
            # OpenCV 默认 BGR，如果原图是 RGB
            # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # cv2.imshow('Image', img)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
        return observations

    @jax.jit
    def train_step(state, batch, key):
        def loss_fn(params):
            logits = state.apply_fn(
                {"params": params},
                batch["observations"],
                rngs={"dropout": key},
                train=True,
            )
            return optax.sigmoid_binary_cross_entropy(logits, batch["labels"]).mean()

        grad_fn = jax.value_and_grad(loss_fn)
        loss, grads = grad_fn(state.params)
        logits = state.apply_fn(
            {"params": state.params},
            batch["observations"],
            train=False,
            rngs={"dropout": key},
        )
        train_accuracy = jnp.mean((nn.sigmoid(logits) >= 0.5) == batch["labels"])

        return state.apply_gradients(grads=grads), loss, train_accuracy

    for epoch in tqdm(range(FLAGS.num_epochs)):
        pos_sample = next(pos_iterator)
        neg_sample = next(neg_iterator)
        batch = concat_batches(pos_sample, neg_sample, axis=0)
        rng, key = jax.random.split(rng)
        obs = data_augmentation_fn(key, batch["observations"])
        batch = batch.copy(
            add_or_replace={
                "observations": obs,
                "labels": batch["labels"][..., None],
            }
        )
        # for i in range(batch['observations']['side_classifier'].shape[0]):
        #     plt.figure(figsize=(8, 8))
        #     plt.imshow(batch['observations']['side_classifier'][i][0][..., ::-1] )
        #     plt.tight_layout()
        #     plt.show()
        rng, key = jax.random.split(rng)
        classifier, train_loss, train_accuracy = train_step(classifier, batch, key)

        print(
            f"Epoch: {epoch+1}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}"
        )

    os.chdir("/home/dexforce/real-world-rl/examples/")
    checkpoints.save_checkpoint(
        os.path.join(os.getcwd(), "hardware2_classifier_ckpt/"),
        classifier,
        step=FLAGS.num_epochs,
        overwrite=True,
    )


if __name__ == "__main__":
    app.run(main)
