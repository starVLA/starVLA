"""Execute StarRUA pose deltas with LIBERO's Panda OSC_POSE controller.

Adapted from the PEAR LIBERO motion controller, copyright contributors to the
PEAR project (Apache-2.0, see PEAR-LICENSE and PEAR-NOTICE). This adapter uses
the simulator's rotations and active OSC scales, and reports native step counts
and task success directly to the StarVLA evaluation loop.
"""

import math
import sys

import numpy as np

POSITION = ("x", "y", "z")
ORIENTATION = ("roll", "pitch", "yaw")
SCHEMA = {"arm": POSITION + ORIENTATION, "gripper": ("width",)}


def validate_action(action):
    """Check the complete LIBERO action before taking any simulator steps."""
    if not isinstance(action, dict) or action.keys() != SCHEMA.keys():
        raise ValueError("Expected arm and gripper objects")
    for part, keys in SCHEMA.items():
        fields = action[part]
        if not isinstance(fields, dict) or fields.keys() != set(keys):
            raise ValueError(f"{part} must contain {', '.join(keys)}")
        for key, number in fields.items():
            if type(number) not in (int, float) or not abs(number) <= sys.float_info.max:
                raise ValueError(f"{part}.{key} must be a finite number")


def _base_pose(env):
    body = env.sim.model.body_name2id("robot0_base")
    return env.sim.data.body_xpos[body], env.sim.data.body_xmat[body].reshape(3, 3)


def _base_angles(base, observation):
    from robosuite.utils.transform_utils import quat2mat

    matrix = base.T @ quat2mat(observation["robot0_eef_quat"])
    sin_pitch = np.clip(-matrix[2, 0], -1.0, 1.0)
    pitch = math.asin(sin_pitch)
    # At the Euler singularity use yaw for the remaining rotation, as in the dataset.
    if abs(sin_pitch) >= 1.0 - 1e-9:
        return np.array([0.0, pitch, math.atan2(-matrix[0, 1], matrix[1, 1])])
    return np.array([math.atan2(matrix[2, 1], matrix[2, 2]), pitch, math.atan2(matrix[1, 0], matrix[0, 0])])


def _finger_gap(observation):
    left, right = observation["robot0_gripper_qpos"]
    return float(left - right)


def robot_state(env, observation):
    """Pose in the robot base frame (centimeters, radians) and finger gap in centimeters."""
    origin, base = _base_pose(env)
    position = (base.T @ (observation["robot0_eef_pos"] - origin)) * 100.0
    angles = _base_angles(base, observation)
    arm = {name: round(float(value), 1) + 0.0 for name, value in zip(POSITION, position)}
    arm.update({name: round(float(value), 2) + 0.0 for name, value in zip(ORIENTATION, angles)})
    return {"arm": arm, "gripper": {"width": round(_finger_gap(observation) * 100.0, 1) + 0.0}}


def _velocity(env):
    site = env.robots[0].controller.eef_name
    data = env.sim.data
    return np.r_[data.get_site_xvelp(site), data.get_site_xvelr(site)]


def _pose_error(observation, target_position, target_orientation):
    from robosuite.utils.transform_utils import quat2axisangle, quat_inverse, quat_multiply

    difference = quat_multiply(target_orientation, quat_inverse(observation["robot0_eef_quat"]))
    if difference[3] < 0.0:
        difference = -difference
    return np.r_[target_position - observation["robot0_eef_pos"], quat2axisangle(difference)]


def _osc_command(env, error, velocity):
    """Brake against measured velocity and correct coupling in the position/orientation OSC."""
    from robosuite.utils.control_utils import opspace_matrices

    span = np.array([0.015] * 3 + [0.15] * 3)
    command = np.clip((error - 0.04 * velocity) / span, -1.0, 1.0)
    robot = env.robots[0]
    osc = robot.controller
    if not osc.uncoupling or np.linalg.norm(error[3:]) > 0.1:
        return command
    joints = env.sim.data.qpos[robot._ref_joint_pos_indexes]
    lower, upper = env.sim.model.jnt_range[robot._ref_joint_indexes].T
    if min((joints - lower).min(), (upper - joints).min()) < 0.2:
        return command

    # With uncoupling enabled, robosuite applies separate operational-space
    # inertias to translation and rotation. Correct the residual cross coupling
    # before passing the normalized offsets to the existing OSC.
    inertia, linear, angular, _ = opspace_matrices(osc.mass_matrix, osc.J_full, osc.J_pos, osc.J_ori)
    separate = np.zeros((6, 6))
    separate[:3, :3], separate[3:, 3:] = linear, angular
    scale = np.asarray(osc.output_max)
    coupling = np.linalg.solve(inertia, separate) * (scale[None, :] / scale[:, None])
    damped_inverse = np.linalg.solve(coupling.T @ coupling + 0.01 * np.eye(6), coupling.T)
    damping = float(osc.kd[0] / osc.kp[0]) * velocity / scale
    correction = (damped_inverse - np.eye(6)) @ (command - damping)
    return np.clip(command + np.clip(correction, -0.5, 0.5), -1.0, 1.0)


def execute_action(env, observation, action, remaining_steps):
    """Execute one dialogue turn. Return the last observation, step count, success, and outcome."""
    validate_action(action)
    if remaining_steps <= 0:
        return observation, 0, False, "budget"

    # Each turn needs camera images only after the motion. Keep proprioception
    # and success checks running at the normal LIBERO control frequency.
    scene = env.env
    cameras = scene.enabled_observables.intersection(("agentview_image", "robot0_eye_in_hand_image"))
    for camera in cameras:
        scene.modify_observable(camera, "enabled", False)
    try:
        observation, steps, success, outcome = _move(env, observation, action, remaining_steps)
    finally:
        for camera in cameras:
            scene.modify_observable(camera, "enabled", True)
    # A global forced observation would advance the sampling clocks of the
    # pose and velocity sensors, changing the next turn's control inputs.
    for camera in cameras:
        sensor = scene._observables[camera]
        sensor.update(scene.model_timestep, scene._obs_cache, force=True)
        observation[camera] = sensor.obs
    return observation, steps, success, outcome


def _move(env, observation, action, remaining_steps):
    from robosuite.utils.transform_utils import mat2quat
    from scipy.spatial.transform import Rotation

    origin, base = _base_pose(env)
    position_cm = (base.T @ (observation["robot0_eef_pos"] - origin)) * 100.0
    position_cm += np.array([action["arm"][k] for k in POSITION], dtype=float)
    target_position = origin + base @ (position_cm / 100.0)
    angles = _base_angles(base, observation) + np.array([action["arm"][k] for k in ORIENTATION], dtype=float)
    target_orientation = mat2quat(base @ Rotation.from_euler("xyz", angles).as_matrix())
    direction = np.sign(float(action["gripper"]["width"]))  # Positive opens both fingers, zero holds.
    gripper = env.robots[0].gripper
    previous_gap = _finger_gap(observation)
    best_distance = best_angle = math.inf
    stalled = stalled_at_rest = 0
    stopping = False
    limit = min(100, remaining_steps)

    error = _pose_error(observation, target_position, target_orientation)
    velocity = _velocity(env)
    for step in range(1, limit + 1):
        opening_error = float(gripper.current_action[0]) - direction
        grip = np.sign(opening_error) if direction and abs(opening_error) > 0.125 else 0.0
        native = np.r_[_osc_command(env, error, velocity), grip]
        observation, _, success, _ = env.step(native)
        if success:
            return observation, step, True, "done"

        error = _pose_error(observation, target_position, target_orientation)
        velocity = _velocity(env)
        distance, angle = np.linalg.norm(error[:3]), np.linalg.norm(error[3:])
        goal_reached = distance < 0.003 and angle < 0.02
        slow = np.linalg.norm(velocity[:3]) < 0.03 and np.linalg.norm(velocity[3:]) < 0.15
        gap = _finger_gap(observation)
        gap_target = 0.08 if direction > 0 else 0.0
        fingers_still = abs(gap - previous_gap) < 0.0005 or abs(gap - gap_target) < 0.005
        fingers_done = direction == 0 or (abs(gripper.current_action[0] - direction) < 0.125 and fingers_still)
        previous_gap = gap
        if slow and fingers_done and (stopping or goal_reached):
            return observation, step, False, "stopped" if stopping else "reached"

        if stopping:
            continue
        if goal_reached or distance < best_distance - 0.001 or angle < best_angle - 0.005:
            best_distance, best_angle = min(distance, best_distance), min(angle, best_angle)
            stalled = stalled_at_rest = 0
        else:
            stalled += 1
            stalled_at_rest = stalled_at_rest + 1 if slow else 0
            if stalled >= 6 or stalled_at_rest >= 2:
                # Contact or a joint limit can leave the commanded pose unreachable.
                if slow and fingers_done:
                    return observation, step, False, "stopped"
                target_position = np.array(observation["robot0_eef_pos"])
                target_orientation = observation["robot0_eef_quat"].copy()
                error = np.zeros(6)
                stopping = True

    return observation, limit, False, "budget" if limit == remaining_steps else "timeout"
