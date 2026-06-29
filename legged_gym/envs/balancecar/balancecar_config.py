from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class BalancecarCfg(LeggedRobotCfg):
  """ balancecar — inherits all legged_robot defaults, only overrides URDF-specific fields """

  class env(LeggedRobotCfg.env):
    num_actions = 2
    num_observations = 16   # lin/ang/gravity/command + wheel velocity + previous action
    episode_length_s = 10

  class terrain(LeggedRobotCfg.terrain):
    # Bootstrap phase: first verify the velocity-PD balance loop on flat ground.
    # Re-enable trimesh terrain curriculum after the flat-ground policy can timeout reliably.
    mesh_type = 'plane'
    curriculum = False
    measure_heights = False
    max_init_terrain_level = 0
    num_rows = 8
    num_cols = 10
    terrain_length = 4.0
    terrain_width = 4.0
    horizontal_scale = 0.05
    vertical_scale = 0.005
    slope_max = 0.25
    rough_height_range = [-0.025, 0.025]
    rough_step = 0.005
    rough_downsampled_scale = 0.15
    # Terrain.make_terrain order: smooth slope, rough slope, stairs up/down, discrete.
    # Keep only slope and rough-slope terrains; zero weights prevent stairs/discrete terrain.
    terrain_proportions = [0.5, 0.5, 0.0, 0.0, 0.0]

  class init_state(LeggedRobotCfg.init_state):
    # balancecar_ref.urdf uses the wheel axle as the base origin; wheel radius is 0.0325 m.
    pos = [0.0, 0.0, 0.0325]
    pitch_range = [-0.035, 0.035]
    yaw_range = [-0.1, 0.1]
    default_joint_angles = {
      "wheel_left_joint": 0.0,
      "wheel_right_joint": 0.0,
    }

  class control(LeggedRobotCfg.control):
    # Policy updates at 50 Hz while the velocity controller and physics still
    # run at 200 Hz. PPO retains a 24-step (0.48 s) horizon at this policy rate.
    decimation = 4
    control_type = 'V'
    # Policy action[0] is common mode; +/-1 maps to wheel no-load speed.
    action_scale = 38.327
    # Policy action[1] is differential yaw mode. At +/-1 it commands the
    # wheel-speed offset required for +/-2*pi rad/s body yaw.
    differential_action_scale = 15.543633806068884
    # Velocity-P slope from the motor torque-speed curve: stall_torque / no_load_speed.
    stiffness = {"wheel_left_joint": 0.0115, "wheel_right_joint": 0.0115}
    damping = {"wheel_left_joint": 0.0, "wheel_right_joint": 0.0}

  class asset(LeggedRobotCfg.asset):
    file = "{LEGGED_GYM_ROOT_DIR}/resources/robot/balancecar/urdf/balancecar_ref.urdf"
    name = "balancecar"
    foot_name = "None"
    penalize_contacts_on = ["base"]
    terminate_after_contacts_on = ["base"]
    self_collisions = 1
    replace_cylinder_with_capsule = False

  class rewards(LeggedRobotCfg.rewards):
    # 不把总 reward clip 到正数，否则失败状态和“保守不动”的梯度容易被抹掉。
    only_positive_rewards = False
    # sigma 控制指数奖励 exp(-error^2 / sigma) 的误差容忍宽度；scale 控制该项在总 reward 里的权重。
    tracking_linx_sigma = 0.005
    # 大范围 yaw 命令下先用宽 sigma 保留学习梯度，再随命令上限从 pi
    # 扩展到 2*pi 时收紧；最终 0.70 分对应约 0.134 rad/s 典型误差。
    tracking_ang_sigma  = 0.05
    tracking_ang_sigma_start = 0.5
    # evoBOT 的线速度/角速度主奖励权重固定为 2:1，不随课程改变任务优先级。
    tracking_ang_scale_start = 2.0
    tracking_ang_scale_final = 2.0
    # pitch_ref: 用期望线加速度生成参考俯仰角，给加速/减速一个物理合理的姿态脚手架。
    # exp(-pitch_error^2 / sigma)：0.0025 对应约 0.05 rad 的误差尺度。
    pitch_ref_sigma = 0.0025
    pitch_ref_accel_gain = 3.0       # a_des = gain * (v_cmd - v) gain设置
    pitch_ref_max_accel = 2.0        # 限制参考加速度，避免把追速度误差直接变成过大倾角
    pitch_ref_max_angle = 0.25       # 参考俯仰角限幅，约 14 deg
    class scales(LeggedRobotCfg.rewards.scales):
      survive            = 0.2       # 每步存活奖励，给早期策略明确的“别摔倒”信号，权重低于速度任务
      # evoBOT 使用 w_lin:w_yaw = 1.0:0.5；这里同比例放大 4 倍，保持现有辅助奖励量级。
      tracking_lin_x_vel = 4.0
      lin_x_error        = 0.0       # 避免惩罚两轮倒立摆起步所需的短暂反向预摆
      tracking_ang_vel   = 2.0
      pitch_ref          = 1.0       # 由期望加速度生成参考俯仰，覆盖加速/减速/零速姿态
      zero_wheel_vel     = -0.0015   # 只在零速度零yaw命令下惩罚轮速，抑制前后乱窜
      lin_vel_z          = -0.5
      action_rate        = -0.015
      dof_acc            = -5e-7
      torques            = -1e-6
      collision          = -0.001
      termination        = -100.0

      # 这些是 LeggedRobot 默认四足奖励；显式置零，避免继承后被误启用。
      ang_vel_xy         = 0.0
      orientation        = 0.0
      tracking_lin_vel = 0.0
      feet_air_time = 0.0

  class commands(LeggedRobotCfg.commands):
    curriculum = True
    max_curriculum = 1.0
    # x/yaw 必须各自达标才同步推进，禁止一项用高分补偿另一项。
    curriculum_lin_tracking_threshold = 0.75
    curriculum_yaw_tracking_threshold = 0.70
    curriculum_min_active_time_frac = 0.25
    curriculum_lin_step = 0.05
    # 联合课程在同一批完整 episode 上同时检查 x/yaw，避免一项单独抢跑。
    curriculum_min_timeouts = 512
    curriculum_min_timeout_rate = 0.90
    zero_command_threshold = 0.05
    # yaw 采样先允许机器人低速/原地自转；线速度高时按横向加速度限制 yaw，避免不可行高动态指令。
    # 最终最高线速度 1 m/s 时仍允许 pi rad/s；由 a_lat=v*yaw 得
    # max_lateral_acc=pi。|v|<=0.5 m/s 时可使用完整 2*pi yaw 范围。
    max_lateral_acc = 3.141592653589793
    yaw_full_speed = 0.5
    yaw_curriculum = True
    yaw_curriculum_initial_max = 3.141592653589793
    yaw_curriculum_max = 6.283185307179586
    yaw_curriculum_step = 0.3141592653589793
    yaw_curriculum_min_active_time_frac = 0.25
    resampling_time = 4.0
    heading_command = False
    class ranges:
      lin_vel_x = [-0.15, 0.15]
      lin_vel_y = [0.0, 0.0]
      ang_vel_yaw = [-6.283185307179586, 6.283185307179586]

  class domain_rand(LeggedRobotCfg.domain_rand):
    # 从一开始启用轻量随机化，避免策略过早绑定到单一仿真参数。
    randomize_friction = True
    friction_range = [0.8, 1.2] # 摩擦力随机化
    randomize_base_mass = True # 随机化机器人base质量
    added_mass_range = [-0.02, 0.02] # 随机化质量范围
    # 轻量随机推扰：base 实现是瞬时改 root xy 速度，不是持续外力；两轮车侧向不可控，所以幅度要小。
    push_robots = True
    push_interval_s = 8.0
    max_push_vel_xy = 0.05
    allow_base_contact_recovery = False
    termination_pitch_limit = 1.05
    termination_grace_s = 0.1
    # Bootstrap ablation: keep the nominal motor model fixed while the policy
    # learns balance and velocity tracking. Other domain randomization remains enabled.
    randomize_actuator = False
    motor_gain_range = [0.95, 1.05]
    motor_strength_range = [0.95, 1.05]
    randomize_action_delay = True
    action_delay_prob = 0.02

  class noise(LeggedRobotCfg.noise):
    add_noise = True
    noise_level = 0.2                # 降低避免加剧抖动

  class normalization(LeggedRobotCfg.normalization):
    clip_actions = 1.0
    # Normalize the final +/-2*pi rad/s yaw state and command to roughly +/-1.
    yaw_obs_scale = 0.15915494309189535


class BalancecarPPO(LeggedRobotCfgPPO):
  class policy(LeggedRobotCfgPPO.policy):
    # Restore the last empirically successful balance-learning baseline.
    # A very small std made PPO KL hypersensitive and collapsed the learning rate.
    init_noise_std = 0.3
    # Hidden dimensions inherit LeggedGym defaults: [512, 256, 128].

  class algorithm(LeggedRobotCfgPPO.algorithm):
    # evoBOT: adaptive PPO, alpha=5e-4, KL threshold=0.008.
    learning_rate = 5e-4
    schedule = 'adaptive'
    desired_kl = 0.008
    entropy_coef = 0.01 # 原0.01
    # Keep the 50 Hz policy's established 24-step physical horizon;
    # 4096 envs * 24 steps / 3 = evoBOT's 32768 samples per mini-batch.
    num_mini_batches = 3

  class runner(LeggedRobotCfgPPO.runner):
    experiment_name = "balancecar"
    num_steps_per_env = 24
