# eval_classifier.py
import os
import glob
import pickle as pkl
import jax
from jax import numpy as jnp
import flax.linen as nn
from flax.training import checkpoints
import numpy as np
import time
from tqdm import tqdm
from absl import app, flags
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from serl_launcher.data.data_store import ReplayBuffer
from agile_control import SimpleRobotController
from serl_launcher.utils.train_utils import concat_batches
from serl_launcher.networks.reward_classifier import (
    create_classifier,
    load_classifier_func,
)
from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT2", "choose ROBOT1(left) or ROBOT2(right)")
flags.DEFINE_string(
    "exp_name", "agile_hardware", "Name of experiment corresponding to folder."
)
flags.DEFINE_integer("batch_size", 512, "Batch size.")
flags.DEFINE_integer("eval_steps", 100, "Number of evaluation steps (batches).")
flags.DEFINE_string("ckpt_dir", "hardware_classifier_ckpt", "Checkpoint directory.")
flags.DEFINE_float("threshold", 0.7, "Classification threshold.")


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

    pos_buffer = ReplayBuffer(
        env.observation_space,
        env.action_space,
        capacity=20000,
        include_label=True,
    )
    os.chdir("/home/dexforce/real-world-rl/datasets")
    success_paths = glob.glob(
        os.path.join(
            os.getcwd(),
            "hardware_insert_task2/eval_reward_success_data",
            "success_data*.pkl",
        )
    )
    for path in success_paths:
        success_data = pkl.load(open(path, "rb"))
        for trans in success_data:
            trans = _prep_transition(trans)
            trans["labels"] = 1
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
            "hardware_insert_task2/eval_reward_failure_data",
            "success_data*.pkl",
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

    print(f"[Eval] failure buffer size: {len(neg_buffer)}")
    print(f"[Eval] success buffer size: {len(pos_buffer)}")

    rng = jax.random.PRNGKey(0)
    rng, key = jax.random.split(rng)
    pos_sample = next(pos_iterator)
    neg_sample = next(neg_iterator)
    sample = concat_batches(pos_sample, neg_sample, axis=0)

    sample_obs = sample["observations"]
    image_keys = config.classifier_keys

    os.chdir("/home/dexforce/real-world-rl/examples")
    ckpt_dir = os.path.join(os.getcwd(), FLAGS.ckpt_dir)
    print(ckpt_dir)
    ckpt_path = checkpoints.latest_checkpoint(ckpt_dir)
    assert ckpt_path is not None, f"No checkpoint found in {ckpt_dir}"
    print(f"[Eval] Loading checkpoint: {ckpt_path}")
    clf_fn = load_classifier_func(key, sample_obs, image_keys, ckpt_path, n_way=2)

    @jax.jit
    def eval_step(batch, debug=False):
        logits = clf_fn(batch["observations"])
        probs = nn.sigmoid(logits)
        preds = probs >= FLAGS.threshold

        labels = batch["labels"]
        labels_bool = labels.astype(jnp.bool_) if labels.dtype != jnp.bool_ else labels
        preds = preds.reshape(labels_bool.shape)

        acc = jnp.mean(preds == labels_bool)

        jax.debug.print("preds[0:8]:  {x}", x=jnp.squeeze(preds).astype(jnp.int32))
        jax.debug.print(
            "labels[0:8]: {x}", x=jnp.squeeze(labels_bool).astype(jnp.int32)
        )
        jax.debug.print("acc:         {x}", x=acc)

        return acc, preds, labels_bool

    all_preds = []
    all_labels = []
    avg_acc = 0.0

    for step in tqdm(range(FLAGS.eval_steps), desc="Evaluating"):
        pos_sample = next(pos_iterator)
        neg_sample = next(neg_iterator)
        batch = concat_batches(pos_sample, neg_sample, axis=0)

        labels = (
            batch["labels"][..., None] if batch["labels"].ndim == 1 else batch["labels"]
        )
        batch = batch.copy(add_or_replace={"labels": labels})

        eval_step_jit = jax.jit(eval_step, static_argnames=("debug",))
        acc, preds, labels_bool = eval_step_jit(batch, debug=True)

        all_preds.append(np.array(preds).flatten())
        all_labels.append(np.array(labels_bool).flatten())
        avg_acc += float(acc.block_until_ready())

    avg_acc /= max(FLAGS.eval_steps, 1)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    cm = confusion_matrix(all_labels, all_preds)

    print("\n========== EVAL RESULTS ==========")
    print(f"Eval steps: {FLAGS.eval_steps} | Batch size: {FLAGS.batch_size}")
    print(f"Classification threshold: {FLAGS.threshold}")
    print(f"Total samples evaluated: {len(all_preds)}")
    print(f"Accuracy: {avg_acc:.4f}")
    print("\nConfusion Matrix:")
    print(f"                Predicted 0  Predicted 1")
    print(f"Actual 0 (失败)    {cm[0, 0]:8d}    {cm[0, 1]:8d}")
    print(f"Actual 1 (成功)    {cm[1, 0]:8d}    {cm[1, 1]:8d}")

    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    print(f"\nDetailed Metrics:")
    print(f"True Negative (TN): {tn} ({tn/total*100:.2f}%) - 正确识别失败")
    print(f"False Positive (FP): {fp} ({fp/total*100:.2f}%) - 失败误判为成功")
    print(f"False Negative (FN): {fn} ({fn/total*100:.2f}%) - 成功误判为失败")
    print(f"True Positive (TP): {tp} ({tp/total*100:.2f}%) - 正确识别成功")

    print(f"\nError Rates:")
    print(f"失败误判为成功的概率 (FP rate): {fp/(fp+tn)*100:.2f}%")
    print(f"成功误判为失败的概率 (FN rate): {fn/(fn+tp)*100:.2f}%")


if __name__ == "__main__":
    app.run(main)
