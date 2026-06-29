"""Headless MuJoCo low-level controller sweep for balancecar sim2sim.

This script keeps the exported policy fixed and sweeps the external
velocity-P controller used in MuJoCo sim2sim:

    tau = kv * (target_wheel_vel - wheel_vel)

It is a diagnostic tool, not a replacement for training-side validation.
"""

import argparse
import os
import re

import mujoco
import numpy as np
import torch


ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
XML_PATH = os.path.join(ROOT, "resources", "robot", "balancecar", "mujoco", "balancecar.xml")
POLICY_PATH = os.path.join(os.path.dirname(__file__), "policy_1.pt")

OBS_SCALES = dict(lin_vel=2.0, ang_vel=0.25, yaw=0.15915494309189535, dof_vel=0.05)
CMD_SCALE = np.array([2.0, 2.0, 0.15915494309189535])
COMMON_ACTION_SCALE = 38.327
DIFF_ACTION_SCALE = 15.543633806068884


def quat_rotate_inverse(q_wxyz, v):
    qw, qx, qy, qz = q_wxyz
    qv = np.array([qx, qy, qz])
    t = 2.0 * np.cross(qv, v)
    return v - qw * t + np.cross(qv, t)


def make_motor_xml(base_xml, torque_limit, integrator):
    xml = re.sub(
        r"<option[^>]*>",
        f'<option timestep="0.005" gravity="0 0 -9.81" integrator="{integrator}">',
        base_xml,
        count=1,
    )
    actuator_xml = f"""
  <actuator>
    <motor name="motor_L" joint="axle_L" ctrllimited="true" ctrlrange="-{torque_limit} {torque_limit}"/>
    <motor name="motor_R" joint="axle_R" ctrllimited="true" ctrlrange="-{torque_limit} {torque_limit}"/>
  </actuator>"""
    return re.sub(r"\n  <actuator>.*?</actuator>", actuator_xml, xml, flags=re.DOTALL)


def command_at(t):
    if t < 1.0:
        return np.array([0.0, 0.0, 0.0])
    if t < 4.0:
        return np.array([0.3, 0.0, 0.0])
    if t < 7.0:
        return np.array([-0.3, 0.0, 0.0])
    return np.array([0.0, 0.0, 0.0])


def reset_model(model, data):
    mujoco.mj_resetData(model, data)
    pitch = 0.01
    data.qpos[3:7] = [np.cos(pitch / 2.0), 0.0, np.sin(pitch / 2.0), 0.0]
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)


def build_obs(data, last_action, command):
    quat = data.sensor("chassis_quat").data.copy()
    lin_vel = quat_rotate_inverse(quat, data.sensor("chassis_vel").data.copy())
    ang_vel = data.sensor("chassis_gyro").data.copy()
    gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -9.81])) / 9.81
    dof_vel = np.array([data.sensor("wheel_L_vel").data[0], data.sensor("wheel_R_vel").data[0]])
    ang_vel *= OBS_SCALES["ang_vel"]
    ang_vel[2] = data.sensor("chassis_gyro").data[2] * OBS_SCALES["yaw"]
    obs = np.concatenate(
        [
            lin_vel * OBS_SCALES["lin_vel"],
            ang_vel,
            gravity,
            command * CMD_SCALE,
            dof_vel * OBS_SCALES["dof_vel"],
            last_action,
        ]
    ).astype(np.float32)
    return obs, lin_vel[0], dof_vel


def action_to_torque(action, wheel_vel, kv, torque_limit):
    action = np.clip(action, -1.0, 1.0)
    common = action[0] * COMMON_ACTION_SCALE
    differential = action[1] * DIFF_ACTION_SCALE
    vel_target = np.clip(
        [common - differential, common + differential],
        -COMMON_ACTION_SCALE,
        COMMON_ACTION_SCALE,
    )
    torque = kv * (vel_target - wheel_vel)
    return np.clip(torque, -torque_limit, torque_limit)


def evaluate(policy, xml, duration_s, kv, torque_limit):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    reset_model(model, data)

    last_action = np.zeros(2)
    action = np.zeros(2)
    speed_errors = []
    speeds = []
    max_pitch = 0.0
    max_qacc = 0.0
    mean_abs_actions = []
    fall_s = None

    num_steps = int(duration_s / model.opt.timestep)
    for step in range(num_steps):
        command = command_at(data.time)
        obs, _, wheel_vel = build_obs(data, last_action, command)
        if step % 4 == 0:
            with torch.no_grad():
                action = policy(torch.from_numpy(obs).unsqueeze(0)).numpy().flatten()
            last_action[:] = action
        data.ctrl[:] = action_to_torque(action, wheel_vel, kv, torque_limit)
        mujoco.mj_step(model, data)

        obs_after, vx, _ = build_obs(data, last_action, command)
        pitch = float(np.arcsin(np.clip(-obs_after[6], -1.0, 1.0)))
        max_pitch = max(max_pitch, abs(pitch))
        max_qacc = max(max_qacc, float(np.max(np.abs(data.qacc))))
        mean_abs_actions.append(float(np.mean(np.abs(action))))

        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or not np.isfinite(data.qacc).all():
            fall_s = step * model.opt.timestep
            break
        if abs(pitch) > 1.05 and fall_s is None:
            fall_s = step * model.opt.timestep

        if 1.0 <= data.time <= 7.0:
            speed_errors.append((command[0] - vx) ** 2)
            speeds.append(vx)

    rmse = float(np.sqrt(np.mean(speed_errors))) if speed_errors else float("nan")
    mean_vx = float(np.mean(speeds)) if speeds else float("nan")
    return dict(
        ok=fall_s is None,
        fall_s=fall_s,
        rmse=rmse,
        max_pitch=max_pitch,
        max_qacc=max_qacc,
        mean_abs_action=float(np.mean(mean_abs_actions)),
        mean_vx=mean_vx,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--integrator", default="Euler")
    parser.add_argument("--kvs", default="0.005,0.01,0.0115,0.015,0.02,0.03")
    parser.add_argument("--forces", default="0.098,0.2,0.441")
    args = parser.parse_args()

    with open(XML_PATH, "r", encoding="utf-8") as f:
        base_xml = f.read()
    policy = torch.jit.load(POLICY_PATH, map_location="cpu")
    policy.eval()

    kvs = [float(v) for v in args.kvs.split(",")]
    forces = [float(v) for v in args.forces.split(",")]

    print("kv tau_limit ok fall_s rmse max_pitch max_qacc mean_abs_action mean_vx")
    for torque_limit in forces:
        for kv in kvs:
            xml = make_motor_xml(base_xml, torque_limit, args.integrator)
            result = evaluate(policy, xml, args.duration, kv, torque_limit)
            fall_s = "None" if result["fall_s"] is None else f"{result['fall_s']:.3f}"
            print(
                f"{kv:<5g} {torque_limit:<9g} {str(result['ok']):<5} {fall_s:<7} "
                f"{result['rmse']:.3f} {result['max_pitch']:.3f} {result['max_qacc']:.0f} "
                f"{result['mean_abs_action']:.2f} {result['mean_vx']:.3f}"
            )


if __name__ == "__main__":
    main()
