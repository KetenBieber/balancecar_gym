"""
sim2sim: Isaac Gym → MuJoCo 策略迁移验证
加载 exported TorchScript 策略，在 MuJoCo 中复现 Isaac Gym 的推理行为
"""
import os
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
import torch

# ========== 1. 加载 MuJoCo 模型 ==========
XML_PATH = os.path.join(os.path.dirname(__file__), "balancecar.xml")
model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

# ========== 2. 加载 TorchScript 策略 ==========
# 改成你实际导出的 policy 路径
POLICY_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..",
    "logs", "balancecar", "exported", "policies", "policy_1.pt"
)
POLICY_PATH = os.path.normpath(POLICY_PATH)
policy = torch.jit.load(POLICY_PATH)
policy.eval()

# ========== 3. Isaac Gym 参数（必须和训练时一致） ==========
OBS_SCALES = {
    "lin_vel": 2.0,
    "ang_vel": 0.25,
    "yaw": 0.15915494309189535,
    "dof_vel": 0.05,
}
COMMANDS_SCALE = np.array([2.0, 2.0, 0.15915494309189535])  # [lin_vel, lin_vel, ang_vel]
COMMON_ACTION_SCALE = 38.327
DIFF_ACTION_SCALE = 15.543633806068884
VEL_KP = np.array([0.0115, 0.0115])
TORQUE_LIMITS = np.array([0.441, 0.441])
CLIP_ACTIONS = 1.0

DT = model.opt.timestep  # 0.005
DECIMATION = 4
POLICY_DT = DT * DECIMATION

# ========== 4. 指令采样（对齐 Isaac Gym _resample_commands） ==========
RESAMPLE_TIME = 4.0
COMMAND_RANGES = {
    "lin_vel_x": [-1.0, 1.0],
    "lin_vel_y": [0.0, 0.0],
    "ang_vel_yaw": [-6.283185307179586, 6.283185307179586],
}

def resample_command():
    vx = np.random.uniform(*COMMAND_RANGES["lin_vel_x"])
    vy = np.random.uniform(*COMMAND_RANGES["lin_vel_y"])
    wyaw = np.random.uniform(*COMMAND_RANGES["ang_vel_yaw"])
    return np.array([vx, vy, wyaw])

command = resample_command()
command_timer = 0.0

# ========== 5. 辅助函数 ==========

def reset_robot(data):
    """对齐 Isaac Gym _reset_root_states: 微小随机 pitch，清零速度"""
    mujoco.mj_resetData(model, data)
    pitch = (np.random.rand() * 2 - 1) * 0.035  # ±2°
    quat = np.array([np.cos(pitch/2), 0.0, np.sin(pitch/2), 0.0])  # [w,x,y,z]
    data.qpos[3:7] = quat
    data.qvel[0:6] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

def quat_rotate_inverse(q, v):
    """用四元数 q 将向量 v 从世界坐标系转到机体坐标系"""
    # q = [w, x, y, z], v = [x, y, z]
    q_w, q_x, q_y, q_z = q
    # q_conj = [w, -x, -y, -z]
    # 简化的旋转公式
    q_vec = np.array([q_x, q_y, q_z])
    t = 2.0 * np.cross(q_vec, v)
    return v - q_w * t + np.cross(q_vec, t)

def build_observation(data, last_action, command):
    """构建与训练一致的 16 维观测"""

    # 姿态：MuJoCo framequat 是 [w,x,y,z]
    quat = data.sensor("chassis_quat").data.copy()  # [w,x,y,z]

    # 机体线速度（需要从世界坐标转到机体坐标）
    vel_world = data.sensor("chassis_vel").data.copy()  # world frame
    base_lin_vel = quat_rotate_inverse(quat, vel_world)

    # 机体角速度（gyro 已经是机体坐标）
    base_ang_vel = data.sensor("chassis_gyro").data.copy()

    # 重力在机体坐标的投影
    gravity_world = np.array([0.0, 0.0, -9.81])
    gravity_body = quat_rotate_inverse(quat, gravity_world)
    projected_gravity = gravity_body / 9.81

    # 连续轮角度不进入策略，仅保留轮速。
    dof_vel = np.array([
        data.sensor("wheel_L_vel").data[0],
        data.sensor("wheel_R_vel").data[0],
    ])

    # 拼接（和 LeggedRobot.compute_observations 顺序一致）
    scaled_ang_vel = base_ang_vel * OBS_SCALES["ang_vel"]
    scaled_ang_vel[2] = base_ang_vel[2] * OBS_SCALES["yaw"]
    obs = np.concatenate([
        base_lin_vel * OBS_SCALES["lin_vel"],           # 3
        scaled_ang_vel,                                    # 3
        projected_gravity,                                # 3
        command[:3] * COMMANDS_SCALE,                    # 3
        dof_vel * OBS_SCALES["dof_vel"],                 # 2
        last_action,                                     # 2
    ])
    return obs.astype(np.float32), dof_vel

def action_to_torque(action, dof_vel):
    """Policy action to wheel torque through the same velocity-P law used in training."""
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

# ========== 6. 主循环 ==========
last_action = np.zeros(2)

print("=" * 60)
print("sim2sim: Isaac Gym → MuJoCo")
print(f"policy: {POLICY_PATH}")
print(f"timestep: {DT}s, policy_dt: {POLICY_DT}s")
print("=" * 60)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # 初始化：Isaac Gym reset 后第一步用 zero action
    reset_robot(data)
    obs, dof_vel = build_observation(data, last_action, command)
    torque = action_to_torque(np.zeros(2), dof_vel)
    data.actuator("motor_L").ctrl = torque[0]
    data.actuator("motor_R").ctrl = torque[1]

    step_counter = 0
    episode_length = 0

    while viewer.is_running():
        # 策略推理（每 POLICY_DT 秒一次）
        if step_counter % DECIMATION == 0:
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                action = policy(obs_tensor).numpy().flatten()
            last_action = action.copy()

        # Policy target is held at 50 Hz, but velocity-P torque is recomputed at 200 Hz.
        torque = action_to_torque(action, dof_vel)
        data.actuator("motor_L").ctrl = torque[0]
        data.actuator("motor_R").ctrl = torque[1]

        # 物理步进
        mujoco.mj_step(model, data)

        # 更新观测
        obs, dof_vel = build_observation(data, last_action, command)

        # 指令刷新
        command_timer += DT
        episode_length += 1
        if command_timer >= RESAMPLE_TIME:
            command = resample_command()
            command_timer = 0.0

        # 终止检测（对齐 Isaac Gym check_termination）
        pitch = np.arcsin(np.clip(-obs[6], -1.0, 1.0))
        chassis_z = data.body("chassis").xpos[2]
        base_contact = chassis_z < 0.02
        if abs(pitch) > 1.05 or base_contact:
            reset_robot(data)
            command = resample_command()
            command_timer = 0.0
            last_action = np.zeros(2)
            obs, dof_vel = build_observation(data, last_action, command)
            episode_length = 0

        step_counter += 1
        viewer.sync()
        time.sleep(DT)
