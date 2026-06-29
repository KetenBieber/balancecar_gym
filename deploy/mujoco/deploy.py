"""
  sim-to-sim: 键盘遥控平衡车
  W/S → 线速度加/减档, A/D → yaw 加/减档, X/Space → 停止
"""
import os
import time
import numpy as np
import torch
import mujoco
import mujoco.viewer

# ========== viewer 内部按键状态 ==========
CMD_STEP_X = 0.1
CMD_STEP_YAW = 0.5
CMD_LIMIT = np.array([1.0, 0.0, 6.283185307179586])
_cmd = np.zeros(3)
_reset_requested = False
_close_requested = False

def _print_command():
    print(f"cmd: vx={_cmd[0]:+.2f} m/s, yaw={_cmd[2]:+.2f} rad/s")

def key_callback(keycode):
    """MuJoCo official viewer key callback. Events are handled only in the viewer window."""
    global _reset_requested, _close_requested

    if keycode == 32:  # Space
        key = " "
    else:
        try:
            key = chr(keycode).lower()
        except (ValueError, OverflowError):
            return

    if key == "w":
        _cmd[0] += CMD_STEP_X
    elif key == "s":
        _cmd[0] -= CMD_STEP_X
    elif key == "a":
        _cmd[2] += CMD_STEP_YAW
    elif key == "d":
        _cmd[2] -= CMD_STEP_YAW
    elif key in ("x", " "):
        _cmd[:] = 0.0
    elif key == "r":
        _reset_requested = True
    elif key == "q":
        _close_requested = True
    else:
        return

    _cmd[:] = np.clip(_cmd, -CMD_LIMIT, CMD_LIMIT)
    _print_command()

def get_command():
    return _cmd.copy()

def consume_reset_request():
    global _reset_requested
    requested = _reset_requested
    _reset_requested = False
    return requested

# ========== 加载 ==========
XML_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "resources", "robot", "balancecar", "mujoco", "balancecar.xml")
model = mujoco.MjModel.from_xml_path(os.path.normpath(XML_PATH))
data = mujoco.MjData(model)

POLICY_PATH = os.path.join(os.path.dirname(__file__), "policy_1.pt")
policy = torch.jit.load(POLICY_PATH)
policy.eval()

OBS_SCALES = dict(lin_vel=2.0, ang_vel=0.25, yaw=0.15915494309189535, dof_vel=0.05)
CMD_SCALE  = np.array([2.0, 2.0, 0.15915494309189535])
COMMON_ACTION_SCALE = 38.327            # common action→wheel speed target(rad/s)
DIFF_ACTION_SCALE = 15.543633806068884  # yaw action→left/right wheel speed offset(rad/s)
VEL_KP = np.array([0.0115, 0.0115])      # 训练侧 V 模式的 p_gains
TORQUE_LIMITS = np.array([0.441, 0.441]) # URDF effort limit
CLIP_ACTIONS = 1.0
DT         = model.opt.timestep         # 0.005
DECIMATION = 4                          # policy 50 Hz, velocity-P/physics 200 Hz

def quat_rotate_inverse(q_wxyz, v):
    qw, qx, qy, qz = q_wxyz
    qv = np.array([qx, qy, qz])
    t = 2.0 * np.cross(qv, v)
    return v - qw * t + np.cross(qv, t)

def build_obs(data, last_action, cmd):
    quat = data.sensor("chassis_quat").data.copy()
    lin_vel  = quat_rotate_inverse(quat, data.sensor("chassis_vel").data.copy())
    ang_vel  = data.sensor("chassis_gyro").data.copy()
    grav     = quat_rotate_inverse(quat, np.array([0., 0., -9.81])) / 9.81
    dof_vel  = np.array([data.sensor("wheel_L_vel").data[0], data.sensor("wheel_R_vel").data[0]])
    ang_vel *= OBS_SCALES["ang_vel"]
    ang_vel[2] = data.sensor("chassis_gyro").data[2] * OBS_SCALES["yaw"]
    return np.concatenate([
        lin_vel * OBS_SCALES["lin_vel"],                      # 3
        ang_vel,                                                # 3
        grav,                                                   # 3
        cmd[:3] * CMD_SCALE,                                   # 3
        dof_vel * OBS_SCALES["dof_vel"],                       # 2
        last_action,                                            # 2
    ]).astype(np.float32), dof_vel

def action_to_torque(action, dof_vel):
    action = np.clip(action, -CLIP_ACTIONS, CLIP_ACTIONS)
    common = action[0] * COMMON_ACTION_SCALE
    differential = action[1] * DIFF_ACTION_SCALE
    vel_target = np.clip(
        [common - differential, common + differential],
        -COMMON_ACTION_SCALE,
        COMMON_ACTION_SCALE,
    )
    torque = VEL_KP * (vel_target - dof_vel)
    return np.clip(torque, -TORQUE_LIMITS, TORQUE_LIMITS)

def reset(data):
    mujoco.mj_resetData(model, data)
    pitch = (np.random.rand() * 2 - 1) * 0.035
    data.qpos[3:7] = [np.cos(pitch/2), 0., np.sin(pitch/2), 0.]
    data.qvel[0:6] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

# ========== 主循环 ==========
print("W/S: vx +/-0.1  X/Space: stop  R: reset  Q: quit")

reset(data)
last_action = np.zeros(2)
cmd = np.zeros(3)
obs, dof_vel = build_obs(data, last_action, cmd)
action = np.zeros(2)
step_counter = 0

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    while viewer.is_running():
        cmd = get_command()
        if _close_requested:
            viewer.close()
            break

        if step_counter % DECIMATION == 0:
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                action = policy(obs_tensor).numpy().flatten()
            last_action = action.copy()

        torque = action_to_torque(action, dof_vel)
        data.actuator("motor_L").ctrl = torque[0]
        data.actuator("motor_R").ctrl = torque[1]

        mujoco.mj_step(model, data)
        step_counter += 1
        obs, dof_vel = build_obs(data, last_action, cmd)

        pitch = np.arcsin(np.clip(-obs[6], -1., 1.))
        if consume_reset_request() or abs(pitch) > 1.05 or data.body("chassis").xpos[2] < 0.02:
            reset(data)
            _cmd[:] = 0.0
            last_action = np.zeros(2)
            cmd = np.zeros(3)
            obs, dof_vel = build_obs(data, last_action, cmd)

        viewer.sync()
        time.sleep(DT)
