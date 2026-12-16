# Adding a new robot to FTC

This guide walks through adding a single arm called `MyArm` and an insertion task called `myarm_insert`. You'll adapt the robot controller, collect demonstrations, run ACT or Diffusion Policy (DP), and train a residual policy. `MyArm` is an example name. You'll create the files and classes described here; FTC does not include a `MyArm` driver.

Start by deciding which parts of the system need to change:

| What you're changing | Where to start |
| --- | --- |
| A new task on the same Agile arm | Reuse the environment. Update the camera crops, reset pose, success criteria, and task registration in Section 3. |
| A different arm with two wrist RGB views, incremental end-effector control, and a fixed gripper during policy execution | Follow all five steps. The arm can have a different joint count as long as its controller can execute the same end-effector commands. |
| Joint-space actions, coordinated dual arms, a policy-controlled gripper, or a different camera count | Changing `setup_mode` alone is not enough. Review the data format, model inputs and outputs, action composition, and replay buffers in Section 5. |

> [!CAUTION]
> Complete the offline checks with the robot disconnected. Agile initialization can release the brakes on both arms, and `reset()` can move the robot. Scripts in `test/`, the `--debug` flag, and the `y` prompt do not prevent motion.

## 1. Isolate the robot driver

Keep the vendor SDK, robot environment, and task configuration separate so you can reuse the driver across tasks.

| Suggested file, relative to the repository root | Responsibility | Reference implementation |
| --- | --- | --- |
| `serl_robot_infra/myarm/controller.py` | Connect, read state, send servo commands, move to the reset pose, stop, and disconnect. | [Agile controller](../test/agile_control.py) |
| `serl_robot_infra/myarm/env.py` | Implement `MyArmEnv` to handle observations, actions, cameras, and episode boundaries. | [AgileEnv](../serl_robot_infra/franka_env/envs/agile_env.py) |
| `examples/experiments/myarm_insert/config.py` | Define `EnvConfig` and `TrainConfig`, assemble the environment, and specify the reward. | [Agile hardware task](../examples/experiments/Agile_hardware/config.py) and [task environment](../examples/experiments/Agile_hardware/wrapper.py) |

Start with `gymnasium.Env` for the new environment. `AgileEnv` calls `controller.agile.servoL`, `MoveL`, `MoveJ`, and the PGC gripper directly, so replacing `SimpleRobotController` alone won't switch drivers. Import the vendor SDK only in the real-hardware branch. Never connect to devices at module import time.

**Convert units at the driver boundary.** Read the measured tool center point (TCP) pose in the robot base frame. Inside the environment, use meters for position, radians for angles, and `qx, qy, qz, qw` for quaternions. Convert units only once. The example below assumes the SDK returns millimeters and `xyz` Euler angles in degrees. If your SDK returns a rotation vector or quaternion, decode that representation instead.

```python
import numpy as np
from scipy.spatial.transform import Rotation

def decode_tcp(pose_mm_deg):
    pose = np.asarray(pose_mm_deg, dtype=np.float64)
    rotation = Rotation.from_euler("xyz", pose[3:], degrees=True)
    return np.concatenate((pose[:3] / 1000, rotation.as_quat()))

tcp = decode_tcp([300, 0, 200, 0, 0, 90])
np.testing.assert_allclose(tcp[:3], [0.3, 0, 0.2])
tool_x = Rotation.from_quat(tcp[3:]).apply([1, 0, 0])
np.testing.assert_allclose(tool_x, [0, 1, 0], atol=1e-6)
```

This example sends no motion commands. After a 90° rotation about the base Z axis, the tool's positive X axis should point along the base's positive Y axis. Use the same case to check your action transform for swapped axes or a rotation applied twice.

## 2. Implement the environment interface

Make `MyArmEnv` accept `config`, `controller`, `fake_env`, and `save_video`. Set `self.config = config` and declare identical observation and action spaces in both the real and offline branches. With `fake_env=True`, create only the spaces or use simulated data. Do not initialize the SDK, gripper, cameras, or SpaceMouse. The learner uses this branch to build the networks and replay buffers.

### Raw observations before wrapping

Both `reset()` and `step()` return an observation with two nested dictionaries, `state` and `images`. Declare their spaces with `gymnasium.spaces.Dict`. The current single-arm policies expect these fields:

| Field | Shape | Meaning |
| --- | --- | --- |
| `state.tcp_pose` | `(7,)` | `[x, y, z, qx, qy, qz, qw]` in the base frame, with a unit quaternion. |
| `state.tcp_vel` | `(6,)` | Linear and angular velocity in the base frame, in m/s and rad/s. If estimating velocity from successive poses, use the measured time between samples. |
| `state.tcp_force`, `state.tcp_torque` | `(3,)` each | Three-axis force and torque. Document the sensor frame, sign conventions, and units. Keep them consistent between collection and deployment. |
| `state.gripper_pose` | `(1,)` | Measured gripper opening from 0 (closed) to 1 (open), not the commanded target. |
| `images.wrist_1`, `images.wrist_2` | `(128, 128, 3)` each | Cropped and resized RGB `uint8` images in the range 0–255. Do not add a time dimension yet. |

If you use an image-based success classifier, supply the images named in `classifier_keys` as well. For example, `side_classifier` can be a different crop of a wrist image rather than a third policy camera. If the arm lacks a force sensor, revise the input features and retrain. Do not substitute missing readings for real measurements and reuse the old weights.

### Actions and episodes

- **Action space:** Set `self.action_space = gymnasium.spaces.Box(-1, 1, (6,), dtype=np.float32)` and `self.temp_action_space = self.action_space`. The policy samples from the first space and residual replay uses the second. The six values are three translation increments followed by three rotation increments, not an absolute pose or joint angles.
- **`reset(*, seed=None, options=None)`:** For a normal reset, follow a verified path to the reset pose. With `options={"move_to_reset": False}`, refresh the state and images and reset the episode counter without moving. Return `(obs, {"succeed": False})`. This lets the pose after positioning or grasping become the new reference pose.
- **`step(action, replaced=False)`:** Keep the second positional argument. The [SpaceMouse wrapper](../serl_robot_infra/franka_env/envs/wrappers.py) uses it to signal an operator override. Execute the action at the configured control rate, read the next observation, and return `(obs, reward, terminated, truncated, info)`. On success, set `info["succeed"] = True` and end the episode. A timeout alone is not a success.
- **`close()`:** Stop sending commands and release the cameras, gripper, and controller. On a communication timeout, invalid state, or out-of-bounds target, stop safely rather than repeating the previous command.

**Keep residual scaling separate from motion scaling.** The actor computes `clip(base_action + RESIDUAL_COEF * delta_action, -1, 1)`. With the `RelativeFrame` wrapper in Section 3, this tool-frame action has already been converted to the base frame by the time it reaches the raw environment. Do not add the residual or rotate the action again.

As in `AgileEnv.step()`, clip the action in the raw environment. Use `ACTION_SCALE[0]` to convert translation to meters per step and `ACTION_SCALE[1]` to convert rotation to radians per step. Construct the incremental rotation from `xyz` Euler angles and apply it as `R_next = R_delta * R_current`. Set the control rate, step sizes, speed limits, and workspace bounds for your robot rather than copying Agile's values.

## 3. Assemble and register the task

Use [Agile_hardware/config.py](../examples/experiments/Agile_hardware/config.py) as a template. Replace the environment import and constructor, and remove device settings and paths that don't apply to your setup.

- `EnvConfig`: Set `BASE_POLICY` to `"act"` or `"diffusion_policy"`. Choose a positive `RESIDUAL_COEF`. Configure `ACTION_SCALE`, `RESET_POSE`, `ABS_POSE_LIMIT_LOW`, `ABS_POSE_LIMIT_HIGH`, `MAX_EPISODE_LENGTH`, camera serial numbers, and image crops.
- `TrainConfig`: Inherit from [DefaultTrainingConfig](../examples/experiments/config.py). Set `setup_mode = "residual-single-arm-fixed-gripper"`, `image_keys = ["wrist_1", "wrist_2"]`, and `proprio_keys` to the five state field names from Section 2.
- `get_environment(self, fake_env=False, save_video=False, classifier=False, controller=None, stack_obs_num=1)`: Create `MyArmEnv` and apply the wrappers below from innermost to outermost. Skip loading classifier weights when `classifier=False`.

| Order | Wrapper | Purpose |
| --- | --- | --- |
| 1 | `SpacemouseIntervention` (real teleoperation only) | Write the operator's action to `info["intervene_action"]` during an override. Preserve this field if you use another input device. |
| 2 | [RelativeFrame](../serl_robot_infra/franka_env/envs/relative_env.py) | Transform actions, velocities, and operator overrides. Express poses relative to the most recent `reset()`. This wrapper does not transform force or torque. |
| 3 | [Quat2EulerWrapper](../serl_robot_infra/franka_env/envs/wrappers.py) | Convert the 7D pose to a 6D vector of position and `xyz` Euler angles. |
| 4 | [SERLObsWrapper](../serl_launcher/serl_launcher/wrappers/serl_obs_wrappers.py) | Flatten the state and move images to the top level of the observation. |
| 5 | [ChunkingWrapper](../serl_launcher/serl_launcher/wrappers/chunking.py) | Add the time dimension with `obs_horizon=stack_obs_num` and `act_exec_horizon=None`. |
| 6 | Success detection | Choose an [image classifier](../examples/experiments/Agile_hardware/config.py) or a [pose-based rule](../examples/experiments/Agile_tube/config.py). Validate thresholds on data from the new task. |

Add this import to [mappings.py](../examples/experiments/mappings.py):

```python
from experiments.myarm_insert.config import TrainConfig as MyArmInsertTrainConfig
```

After the existing `CONFIG_MAPPING` dictionary definition, register the configuration class, not an instance:

```python
CONFIG_MAPPING["myarm_insert"] = MyArmInsertTrainConfig
```

You can now select the task with `--exp_name=myarm_insert`. **Registering a task does not switch the hardware driver.** In the original scripts, `--robot_name` only selects the left or right Agile arm.

## 4. Replace hardware calls in the entry points

Give the task configuration a common way to create the controller and gripper. Select the configuration by `exp_name` first, then create devices only in the real-hardware branch. The following scripts still call Agile or PGC directly, so update each one you plan to use.

| Entry point | What to change or verify |
| --- | --- |
| [record_success_fail.py](../examples/record_success_fail.py) | If you use an image classifier, replace the top-level Agile and PGC imports, `init()`, and the gripper calls. Check whether the second `reset()` will move the arm after grasping. |
| [record_demos.py](../examples/record_demos.py) | Replace controller and gripper initialization and the open/close calls. The recorder sends zero actions by default and relies on teleoperation. Verify that it saves the operator's actions and keeps the episode only when `info["succeed"]` is true. |
| [eval_base_policy.py](../examples/eval_base_policy.py) | Replace the controller and gripper in `main()`. This script skips the D435 approach, so you can evaluate the base policy separately. |
| [train_residual_rl.py](../examples/train_residual_rl.py) | In `run()`, select the task configuration before calling `init()`. Replace the PGC calls in `actor()` and the pose query, `env.controller.agile.MoveL`, and `env.update_currpos()` in `start_episode()`. Training and residual evaluation share this sequence. |

**If you keep the fixed D435**, follow the [localization guide](../README.md#d435-localization) to recalibrate `T_cam2base` for the camera and robot base. Check the result against a known point. `BrainClient.locate()` returns meters. The Agile example multiplies XY by 1000, fixes Z at 150 mm, and keeps the current orientation. These choices are specific to that setup. Adapt the prompt, approach height, and path to your task. Verify the target before sending a motion command. The original script moves **before** the `y` prompt.

**If you don't use a D435**, change both the `--d435_calibration` check and `BrainClient` creation in `main()`. Replace localization and the approach motion in `start_episode()` with a verified fixed starting pose or manual positioning. Omitting the flag alone raises an error. After grasping, still call `reset(options={"move_to_reset": False})` to refresh the observation without moving.

## 5. Validate offline before testing on hardware

After completing Sections 1–3, confirm that the offline branch never accesses devices. Follow the [installation instructions](../README.md#installation) for the full environment and set `FTC_ROOT` and `PYTHONPATH`. Check the spaces the learner will use without calling `reset()` or `step()` on a real robot:

```bash
cd "$FTC_ROOT/examples"
python - <<'PY'
import numpy as np
from experiments.mappings import CONFIG_MAPPING

task = CONFIG_MAPPING["myarm_insert"]()
env = task.get_environment(fake_env=True, controller=None, classifier=False, stack_obs_num=1)
try:
    assert task.setup_mode == "residual-single-arm-fixed-gripper"
    assert task.image_keys == ["wrist_1", "wrist_2"]
    assert env.config.RESIDUAL_COEF > 0
    for space in (env.action_space, env.temp_action_space):
        assert space.shape == (6,) and space.dtype == np.float32
        assert np.all(space.low == -1) and np.all(space.high == 1)
    assert env.observation_space["state"].shape == (1, 19)
    for key in task.image_keys:
        image = env.observation_space[key]
        assert image.shape == (1, 128, 128, 3) and image.dtype == np.uint8
    print("myarm_insert: spaces OK")
finally:
    env.close()
PY
```

Passing this check confirms the declared spaces, not the values the robot reports. Complete each check below before moving to the next one:

1. **Simulated observations.** Feed distinct, known values into each field and inspect `obs["state"][0]` after wrapping. The current layout is `[0:1]` gripper opening, `[1:4]` force, `[4:10]` relative pose, `[10:13]` torque, and `[13:19]` velocity. Don't infer the order from the `proprio_keys` list alone. After a second reset with `move_to_reset=False`, the relative pose should be near zero and the simulated driver should receive no motion commands.
2. **Read-only hardware checks.** Verify the TCP, payload, sensor offsets, camera order, and image colors. Confirm that the emergency stop, speed limits, workspace limits, and timeout stop work. Only then test axis directions, reset, and operator overrides at low speed in a clear workspace.
3. **One demonstration.** [Record a successful episode](../README.md#collect-demonstrations). Check that the recorded actions are nonzero during motion and match the operator's directions. Inspect the terminal frame and success flag. Then try an unsuccessful episode and verify that the recorder discards it.
4. **Training and evaluation.** Collect at least two complete successful episodes and [train the base policy](../README.md#base-policy-training) on the new robot's data. Evaluate it on its own before [labeling residual demonstrations](../README.md#prepare-residual-demonstrations) and [starting residual training](../README.md#residual-rl). Use the same base policy and weights for labeling and deployment. Match `RESIDUAL_COEF` across labeling, actor, and learner. Relabel after changing the weights or coefficient.

### If your policy interface differs

The [pretraining script](../pretrain_scripts/train_base_policy.py) appends a zero to each 6D action to create a seventh gripper value. The [base policy adapter](../serl_launcher/serl_launcher/base_policy/__init__.py) reads two wrist images, and residual labeling and online execution use only the first six action values.

For a policy-controlled gripper, joint-space control, or a different camera layout, update the demonstration format, model architecture and normalization, deployment inputs, residual labels, action composition, and replay spaces together. Retrain after making those changes. Matching shapes alone does not mean weights from another robot will transfer safely.
