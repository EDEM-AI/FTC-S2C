# FTC: Focus-Then-Contact

**Speeding Up Contact-Rich Task Learning with Affordance-Guided Real-World Residual Reinforcement Learning**

FTC builds on HIL-SERL to train contact-rich manipulation policies on real robots. The Agile workflow combines a fixed RealSense D435 for initial positioning, a local ACT or Diffusion Policy (DP) for reference actions, and a residual policy that learns corrections from demonstrations and online experience.

**Have demonstrations already?** [Install the offline dependencies](#installation), then go straight to [base policy training](#base-policy-training). Training ACT or DP does not require a robot, a camera, a VLM server, or a running RL learner.

> [!CAUTION]
> The actor, evaluation, data collection, and several scripts in `test/` control real hardware. Agile initialization can release the brakes on **both arms**, even when `--robot_name` selects one. Verify both workspaces, the emergency stop, TCP, payload, reset poses, and motion limits before running these commands. Do not run `pytest test/` as a software test suite.

## How FTC works

```text
Once per episode:
  Fixed D435 color + prompt -> MolmoPoint -> pixel
  Pixel + aligned depth + hand-eye calibration -> approach pose

At each control step:
  Wrist RGB + robot state -> ACT or DP -> base action
  Observation + base action -> residual policy -> correction
  Base action + scaled correction -> robot or human override -> replay
  Online replay + demonstrations -> learner -> updated residual policy
```

The actor runs the robot, base policy, and residual policy. The learner updates the residual networks and publishes parameters through AgentLace. Only the residual actor needs the base policy checkpoint and the fixed D435. The two wrist cameras provide the policy images; the fixed D435 is not a third policy input.

## Installation

Use Python 3.10 on Linux for training and robot control. For the VLM server alone, skip to [D435 localization](#d435-localization). Start in the repository root. In each new terminal, activate `ftc` and repeat the two `export` commands from that directory so the scripts use this checkout's packages and Agile adapters.

```bash
conda create -n ftc python=3.10 -y
conda activate ftc
export FTC_ROOT="$PWD"
export PYTHONPATH="$FTC_ROOT/serl_launcher:$FTC_ROOT/serl_robot_infra:$FTC_ROOT/test:$FTC_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install --upgrade pip setuptools wheel
```

Choose the installation that matches the machine:

| Use case | Command from the repository root |
| --- | --- |
| Offline ACT/DP training, inference, and lighting augmentation | `python -m pip install -r third_party/base_policy_requirements.txt` |
| Robot actor or RL learner, including ACT/DP | `python -m pip install -r requirements.txt` |
| MolmoPoint GPU server | Use a **separate environment** as described in [D435 localization](#d435-localization) |

The full installation includes both local SERL packages in editable mode. It requires Git for AgentLace and the system HIDAPI library for the SpaceMouse backend (`libhidapi-hidraw0` on Ubuntu). The old `requirement.txt` filename forwards to [requirements.txt](./requirements.txt). The training stack pins NumPy 1.26.4, JAX 0.5.3, PyTorch 2.9.1, and torchvision 0.24.1. Install the matching PyTorch wheels for your platform if you need a specific CUDA or CPU build.

```bash
# Optional: CUDA 12 support for the JAX learner or actor
python -m pip install 'jax[cuda12]==0.5.3'

# Optional: run the demonstration-labeling notebook locally
python -m pip install jupyterlab ipykernel

# Optional: YOLOE background replacement, not needed for lighting alone
python -m pip install 'ultralytics==8.4.36' 'opencv-python==4.11.0.86'

python -m pip check
```

The Python requirements do not install robot firmware, ROS controllers, model weights, or camera calibration. Use only trusted pickle files, checkpoints, model code, and network peers.

## Tasks and hardware

**Using a different robot?** Follow the [new robot integration guide](./docs/adding-a-robot.md) to adapt the controller, register a task, and check the policy inputs offline. `--robot_name` selects an Agile arm, not a different robot driver.

Select a task with `--exp_name`. The [task registry](./examples/experiments/mappings.py) maps each name to a `TrainConfig`. These four Agile tasks use `residual-single-arm-fixed-gripper`:

| Task | Default base policy | `RESIDUAL_COEF` | Configuration |
| --- | --- | ---: | --- |
| `agile_hardware` | `diffusion_policy` | 1.0 | [Hardware insertion](./examples/experiments/Agile_hardware/config.py) |
| `agile_usb` | `act` | 0.5 | [USB insertion](./examples/experiments/Agile_usb/config.py) |
| `agile_charger` | `act` | 0.5 | [Charger insertion](./examples/experiments/Agile_charger/config.py) |
| `agile_tube` | `act` | 0.5 | [Tube insertion](./examples/experiments/Agile_tube/config.py) |

The registry also includes the Franka tasks `ram_insertion`, `usb_pickup_insertion`, `object_handover`, and `egg_flip`. See the [Franka infrastructure guide](./serl_robot_infra/README.md) for the ROS controller and HTTP server. The commands below describe the Agile workflow, not the Franka launch sequence.

### Before connecting the robot

1. Supply your own `test/agile_config.json` and DIANA SDK shared libraries for `test/AGILE_API` and `test/AGILE_API1`. These machine-specific files are not tracked by Git. Update the hard-coded working directory in [DianaApi.py](./test/AGILE_API/DianaApi.py) to this checkout's `test/` directory. Both bindings change the working directory; use absolute data and checkpoint paths.
2. Configure the [PGC gripper](./test/pgc_gripper/pgc_control.py) serial port and confirm USB, serial, and SpaceMouse access. The default gripper device is `/dev/ttyRightGripper`.
3. In the task `config.py` and `wrapper.py`, check `REALSENSE_CAMERAS`, `IMAGE_CROP`, `image_keys`, `classifier_keys`, reset and target poses, `ABS_POSE_LIMIT_LOW/HIGH`, `ACTION_SCALE`, and `MAX_EPISODE_LENGTH`. Replace site-specific checkpoint paths.
4. If `USE_YOLO_DATA_AUGMENTATION` is enabled, set `YOLO_MODEL_PATH`, `PROMPTS`, and the wrist-specific gripper polygons. This setting controls online augmentation independently of offline training.
5. Verify [D435 localization](#d435-localization) before starting a residual actor. Its approach motion runs **before** the `y` prompt.

### Hardware utilities

| Entry point | What it does |
| --- | --- |
| [test_camera.py](./test/test_camera.py) | Previews two RealSense cameras without controlling the robot. |
| [test_position_query.py](./test/test_position_query.py) | Initializes the arms and exposes interactive queries and motion commands. Review the hard-coded targets first. |
| [spacemouse_delta_teleop_threaded.py](./test/spacemouse_delta_teleop_threaded.py) | Sends continuous SpaceMouse commands. Rotation is locked by default; `--no-gripper` disables gripper control. |
| [test_safety.py](./test/test_safety.py) | Sends a real Cartesian motion to a preset target. It is not a dry run. |
| [test_agile_env.py](./test/test_agile_env.py) | Legacy prototype that references an unavailable teleoperation module. |

## Collect demonstrations

Skip this section if you have successful demonstration PKLs. The [recorder](./examples/record_demos.py) uses the task's success signal to keep completed, successful episodes. Configure that signal first.

### Reward classifier

For classifier-based tasks, collect successful and unsuccessful observations with a SpaceMouse. Press Space to mark the next sampled transition as successful. Include near misses and misaligned contacts among the negatives.

```bash
cd "$FTC_ROOT/examples"
python record_success_fail.py --exp_name=agile_hardware --robot_name=ROBOT2 --successes_needed=200
```

The recorder writes to `./classifier_data/`. The [classifier trainer](./examples/train_reward_classifier.py) and [evaluator](./examples/eval_reward_classifier.py) contain experiment-specific working directories and file patterns. Point them at your training and held-out data, check the expected image keys, and set the checkpoint path in the task configuration before recording demonstrations. `agile_tube` currently uses a pose-based success rule instead.

```bash
python train_reward_classifier.py --exp_name=agile_hardware --num_epochs=500 --batch_size=512
python eval_reward_classifier.py --exp_name=agile_hardware \
  --ckpt_dir="$FTC_ROOT/examples/hardware_classifier_ckpt" --threshold=0.7
```

### Successful trajectories

```bash
cd "$FTC_ROOT/examples"
python record_demos.py --exp_name=agile_hardware --robot_name=ROBOT2 \
  --successes_needed=20 --output_dir="$FTC_ROOT/datasets/hardware_insert_task2"
```

Each PKL contains a list of transitions with `observations`, `actions`, `next_observations`, `rewards`, `masks`, `dones`, and `infos`. When an operator intervenes, the recorder saves the executed intervention action. It records measured gripper opening in the state, not a separate target opening. Opening and closing happen outside the policy steps, so fixed-gripper demonstrations alone cannot teach active grasping.

## Base policy training

Use the **original demonstration PKL**, not a residual-labeled replay file. The [shared training script](./pretrain_scripts/train_base_policy.py) splits trajectories at `dones`, holds out 10% of complete episodes (at least one), and computes normalization statistics on the training set. Provide at least two complete episodes.

| Field | Data contract |
| --- | --- |
| `wrist_1`, `wrist_2` | RGB `uint8` arrays, each shaped `(1, 128, 128, 3)` in the PKL |
| `state` | 19 values: measured opening (1), force (3), relative pose (6), torque (3), velocity (6). A legacy 18D state gets a leading zero. |
| `actions` | 7 values for ACT/DP: translation (3), rotation (3), gripper (1). Training appends a zero to 6D arm actions. |
| Online output | By default, each model predicts a `(10, 7)` action chunk. `create_base_policy` returns the first 7D action. The fixed-gripper actor adds a residual only to its 6 arm values. |

Set `DEMO` to the actual recording. Choose one of the following training commands:

```bash
cd "$FTC_ROOT"
DEMO="$FTC_ROOT/datasets/hardware_insert_task2/agile_hardware_data_39_demos_2026-07-20_12-02-47.pkl"

python pretrain_scripts/train_base_policy.py --base_policy=act --demo_path "$DEMO"
python pretrain_scripts/train_base_policy.py --base_policy=diffusion_policy --demo_path "$DEMO"
```

| Policy | Training config | Deployment config | Default checkpoint |
| --- | --- | --- | --- |
| ACT | [act_train.json](./third_party/configs/act_train.json) | [base_policy_act.json](./third_party/configs/base_policy_act.json) | `base_policy_checkpoints/act/best.pt` |
| DP | [diffusion_policy_train.json](./third_party/configs/diffusion_policy_train.json) | [base_policy_diffusion.json](./third_party/configs/base_policy_diffusion.json) | `base_policy_checkpoints/diffusion_policy/best.pt` |

ACT trains a 10-step CVAE, masks padded actions, and uses pretrained ResNet-18 weights by default. DP denoises a 16-step horizon and uses EMA weights for validation and saving. Both save the best validation checkpoint with the model configuration and normalization statistics.

Defaults are `--epochs=100 --batch_size=8 --device=cuda`. Use `--config` to override training settings and `--output_dir` to keep tasks separate. Set `checkpoint` and `device` in the deployment JSON for inference. Relative deployment paths resolve from the FTC root. A custom deployment file is selected with `--base_policy_config`.

### Optional offline augmentation

The [augmentation script](./offline_data_augmentation.py) reads demonstration PKLs directly. It changes only the two wrist images in `observations` and `next_observations`, keeps lighting and texture parameters consistent within an episode, and reuses each augmented next frame as the following observation. It preserves states, actions, classifier images, and episode boundaries.

```bash
cd "$FTC_ROOT"
python offline_data_augmentation.py --demo-path "$DEMO" --background-ratio 0 --seed 42
python pretrain_scripts/train_base_policy.py --base_policy=diffusion_policy \
  --demo_path "$DEMO" --augmented_demo_path "${DEMO%.pkl}_aug.pkl"
```

`--background-ratio 0` applies brightness and color lighting without loading YOLOE. To also randomize dark background regions, install the optional YOLOE dependencies, supply the segmentation weights, and adapt the prompts to the task:

```bash
python offline_data_augmentation.py --demo-path "$DEMO" --background-ratio 0.5 \
  --model-path /path/to/yoloe-26x-seg.pt --prompts 'white strip' 'white charger' 'white power'
```

The output is `<stem>_aug.pkl` next to the input unless `--output-dir` is set. For multiple files, list the augmented copies in the same order as the originals. **Do not combine both lists under `--demo_path`.** Using `--augmented_demo_path` adds copies only for training episodes and keeps validation on original images. ACT uses the same flags.

## Prepare residual demonstrations

Open [image_preprocess.ipynb](./image_preprocess.ipynb) from the repository root after training the base policy:

1. Set `PKL_PATH` to the original demonstration file, run the first cell, and inspect the wrist images and dimensions.
2. Set `BASE_POLICY`, `BASE_POLICY_CONFIG`, and `RESIDUAL_COEF` to match the online actor. `None` selects the default deployment JSON. Run the second cell.
3. Pass the new `<stem>_act_residual.pkl` or `<stem>_diffusion_policy_residual.pkl` to the learner. The input file is unchanged.

```text
residual_actions = (actions - base_actions) / RESIDUAL_COEF
executed_action  = clip(base_action + RESIDUAL_COEF * residual_action, -1, 1)
```

The notebook stores 19D states and 6D arm actions, including `base_actions` and `next_base_actions`. The next reference is reused at the following step so stochastic DP does not sample the same state twice. Terminal next references are zero. Relabel the original demonstrations if you change the base policy, weights, or residual scale.

## D435 localization

The fixed D435 captures color and aligned depth on the actor host. MolmoPoint receives the full color image and prompt and returns a pixel. [BrainClient](./serl_launcher/serl_launcher/utils/motion_planning_client.py) uses the depth from that same frame, the color intrinsics, and the camera-to-base transform to compute a 3D position. No separate capture server, shared image folder, or stereo inference model is required for this workflow.

**Camera-only check.** This saves an RGB image and a 16-bit aligned depth PNG under `d435_data/`. Multiply raw depth by the printed depth unit to obtain meters. No calibration, VLM, or robot connection is needed.

```bash
cd "$FTC_ROOT"
python d435_capture_once.py --serial=YOUR_D435_SERIAL
```

**VLM server.** On the GPU host, set `checkpoint_dir` in [VLM_server.py](./VLM_server.py) to a local `allenai/MolmoPoint-8B` snapshot. The server loads the model on GPU 0 in BF16, runs code from the checkpoint, and exchanges pickled messages on port `1111`. Use a trusted model and a private network. From the repository root, create a separate environment:

```bash
conda create -n ftc-vlm python=3.11 -y
conda activate ftc-vlm
python -m pip install -r requirements-vlm.txt
python VLM_server.py
```

**Calibration and localization check.** Back on the actor host in the `ftc` environment, use an eye-to-hand JSON for the installed D435 and the selected arm. It must contain `session.camera.serial_number`, `session.camera.image_size_wh` in width-height order, and a 4x4 `T_cam2base` mapping the RGB optical frame into the robot base frame, with translation in meters. Do not reuse another camera's or another arm's transform.

```bash
cd "$FTC_ROOT"
CALIB=/absolute/path/to/calibration_result.json
VLM_HOST=192.168.3.77
python motion_planning_client.py --d435_calibration="$CALIB" --vlm_host="$VLM_HOST" \
  --prompt='Point to the left black circle of white power strip on the tablecloth.'
```

This check does not move the robot. Inspect `visualization.png` on the server and verify the reported base coordinates against a known physical point. In [start_episode()](./examples/train_residual_rl.py), change the example power-strip prompt for other tasks and verify the approach height. Both training and evaluation use the detected XY, fixed Z of 150 mm, and current orientation. Detection failure or invalid depth stops the approach. The approach is not stored in replay.

## Residual RL

Use separate terminals for the learner and actor. Set the following variables in **both** terminals after activating the environment and exporting `FTC_ROOT` and `PYTHONPATH`. Use a new run directory when changing the objective or base policy. If the processes are on different machines, make the checkpoint and replay paths available where needed.

```bash
cd "$FTC_ROOT/examples"
TASK=agile_hardware
POLICY=diffusion_policy
LOSS=sac
RUN="$FTC_ROOT/checkpoints/${TASK}_${POLICY}_${LOSS}"
```

### Learner

Set `LABELED` to the output of the notebook. Repeat `--demo_path` for additional labeled files. The learner samples half a batch from online replay and half from demonstrations and interventions. `--debug` disables Weights & Biases logging.

The task registry imports `pynput` even on the learner. On a headless learner without an X display, set `PYNPUT_BACKEND=dummy` in the learner terminal only. Do not use the dummy backend for data collection or robot control.

```bash
LABELED=/absolute/path/to/recording_diffusion_policy_residual.pkl
python train_residual_rl.py --learner --exp_name="$TASK" --actor_loss="$LOSS" \
  --demo_path="$LABELED" --checkpoint_path="$RUN"
```

### Actor

Start the VLM server and verify the calibration first. Set `LEARNER_IP` to the learner's address, or `localhost` when both processes share a host. The actor records executed actions in online replay and also sends operator interventions to the demonstration buffer.

```bash
LEARNER_IP=localhost
CALIB=/absolute/path/to/calibration_result.json
VLM_HOST=192.168.3.77
python train_residual_rl.py --actor --exp_name="$TASK" --robot_name=ROBOT2 \
  --ip="$LEARNER_IP" --base_policy="$POLICY" --actor_loss="$LOSS" \
  --d435_calibration="$CALIB" --vlm_host="$VLM_HOST" --checkpoint_path="$RUN"
```

### SAC or TD3-style updates

The default is `--actor_loss=sac`. For TD3-style training, set `LOSS=TD3_style` before defining `RUN` in both terminals. Use the same objective at evaluation. Switching objectives does not require relabeling demonstrations if the base policy and residual scale stay the same.

```text
actor_loss = 10 * MSE(a, target) - mean(min(Q1(s, a), Q2(s, a)))
```

- `a` is the clipped, composed arm action. `human_steps` selects the executed action for demonstrations and human interventions, and the original base action for autonomous steps.
- `--trl_bc_weight=10` and `--trl_q_weight=1` control the two terms. `--trl_ref_dropout=0.5` drops the whole reference input per sample only in the actor loss. Composition and supervision still use the original reference.
- TD3-style updates use a fixed residual standard deviation of `0.05`, no temperature updates, and the residual mean at evaluation. The target actor uses the next observation and next base action. The critic loss sums both Q networks' MSEs.
- Each round updates the critics `cta_ratio` times, then updates the actor on the last batch and soft-updates the target networks.

### Evaluation on the robot

Run either command from `examples/` with the matching task and deployment configuration. Base-only evaluation does not run the D435 approach. Residual evaluation does, but does not need a running learner. Replace `2000` with a saved checkpoint step.

```bash
python eval_base_policy.py --exp_name="$TASK" --robot_name=ROBOT2 --base_policy="$POLICY"

python train_residual_rl.py --actor --exp_name="$TASK" --robot_name=ROBOT2 \
  --base_policy="$POLICY" --actor_loss="$LOSS" --checkpoint_path="$RUN" \
  --d435_calibration="$CALIB" --vlm_host="$VLM_HOST" \
  --eval_checkpoint_step=2000 --eval_n_trajs=20 --save_video
```

## Optional progress reward

[Train a progress model](./examples/train_progress_reward.py) from frozen ResNet-18 image features and robot state. Match the camera order and state fields to the task. The trainer combines progress regression, Monte Carlo returns, and temporal-difference consistency. Use the output run directory containing `progress_model_best.pt` and `state_stats.pt` for [evaluation](./examples/eval_progress_reward.py). The evaluator needs `ffmpeg` on `PATH` when saving video.

```bash
cd "$FTC_ROOT/examples"
python train_progress_reward.py --data_dir=/path/to/trajectories \
  --output_dir=/path/to/progress_runs --side_key=wrist_1 --wrist_key=wrist_2 --device=cuda
python eval_progress_reward.py --checkpoint_dir=/path/to/progress_runs/run_name \
  --data_dir=/path/to/held_out_trajectories --save_video
```

In the task's `TrainConfig`, set `use_dense_reward = True`, `progress_reward_model_path`, and `progress_reward_device`. Set `progress_reward_stats_path` only if the statistics are elsewhere. By default, the sparse reward is 0 or 1. With dense rewards, the wrapper returns predicted progress plus 2 on success. The original success rule still determines task completion.

## Other entry points

These are separate experiments, not additional base policies for the Agile residual actor. Review their task-specific paths and dependencies before use.

| Script | Purpose |
| --- | --- |
| [train_rlpd.py](./examples/train_rlpd.py) | RLPD / HIL-SERL training |
| [train_conrft_octo.py](./examples/train_conrft_octo.py) | ConRFT with a separate Octo installation and checkpoint |
| [train_hgdagger.py](./examples/train_hgdagger.py) | Human corrections with HG-DAgger |
| [train_bc.py](./examples/train_bc.py) and [train_residual_bc.py](./examples/train_residual_bc.py) | Behavior cloning and residual behavior cloning |
| [train_flow_matching_bc.py](./examples/train_flow_matching_bc.py) | Flow matching with action chunks |

## Credits and licenses

FTC builds on [HIL-SERL](https://github.com/rail-berkeley/hil-serl)/SERL, JAXRL, and AgentLace. The local base policy implementations are adapted from [ACT](./third_party/act/LICENSE) and [Diffusion Policy](./third_party/diffusion_policy/LICENSE). Additional experiments use [YOLOE](https://docs.ultralytics.com/models/yoloe) and [MolmoPoint](https://huggingface.co/allenai/MolmoPoint-8B). See the [project license](./LICENSE) and the respective third-party licenses.
