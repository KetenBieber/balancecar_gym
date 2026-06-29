# 环境类
import numpy as np
import torch

from isaacgym import gymtorch
from isaacgym.torch_utils import torch_rand_float

from legged_gym.envs.base.legged_robot import LeggedRobot


class BalancecarRobot(LeggedRobot):

  def compute_observations(self):
    """Build the minimal 16-D observation without unbounded wheel angles."""
    ang_vel = self.base_ang_vel * self.obs_scales.ang_vel
    ang_vel[:, 2] = self.base_ang_vel[:, 2] * self.cfg.normalization.yaw_obs_scale
    commands = self.commands[:, :3] * self.commands_scale
    commands[:, 2] = self.commands[:, 2] * self.cfg.normalization.yaw_obs_scale
    self.obs_buf = torch.cat((
        self.base_lin_vel * self.obs_scales.lin_vel,
        ang_vel,
        self.projected_gravity,
        commands,
        self.dof_vel * self.obs_scales.dof_vel,
        self.actions,
    ), dim=-1)
    if self.add_noise:
      self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

  def step(self, actions):
    """Record policy-action bounds diagnostics before the base class clips actions."""
    clip_actions = self.cfg.normalization.clip_actions
    raw_actions = actions.detach().to(self.device)
    self.raw_action_abs_step = torch.mean(torch.abs(raw_actions), dim=1)
    self.action_clip_frac_step = torch.mean(
        (torch.abs(raw_actions) > clip_actions).float(), dim=1
    )
    self.action_near_limit_frac_step = torch.mean(
        (torch.abs(raw_actions) > 0.95 * clip_actions).float(), dim=1
    )
    self._init_actuator_rand_buffers()
    applied_actions = torch.where(self.action_delay_mask, self.delayed_actions, raw_actions)
    self.delayed_actions[:] = raw_actions
    return super().step(applied_actions)

  # ========== rewards ==========
  
  def _reward_survive(self):
    """ 每步存活奖励；提供早期稳定训练信号，但主要任务仍由速度/姿态奖励决定。 """
    return torch.ones(self.num_envs, device=self.device)

  def _reward_tracking_lin_x_vel(self):
    """非零 x 命令下的指数速度跟踪奖励。

    零命令不在这里获得满额跟踪奖励，避免策略通过长期原地不动抬高总回报。
    零命令稳定性由 lin_x_error、pitch_ref、survive 和 zero_wheel_vel 约束。
    """
    error = self.commands[:, 0] - self.base_lin_vel[:, 0]
    active = torch.abs(self.commands[:, 0]) > self.cfg.commands.zero_command_threshold
    tracking = torch.exp(-torch.square(error) / self.cfg.rewards.tracking_linx_sigma)
    return tracking * active.float()

  def _reward_lin_x_error(self):
    """ 线速度误差的线性惩罚，补足指数奖励在大误差区间梯度变弱的问题。 """
    return torch.abs(self.commands[:, 0] - self.base_lin_vel[:, 0])

  def _get_pitch_ref(self):
    """ 根据期望加速度生成参考俯仰角。

    线速度误差先变成期望加速度，再用 atan(a/g) 映射成倾角。
    这样零速/小速度时 pitch_ref 接近 0，加速时允许顺势倾斜，减速时允许反向倾斜。
    """
    a_des = self.cfg.rewards.pitch_ref_accel_gain * (self.commands[:, 0] - self.base_lin_vel[:, 0])
    a_des = torch.clamp(
        a_des,
        min=-self.cfg.rewards.pitch_ref_max_accel,
        max=self.cfg.rewards.pitch_ref_max_accel,
    )
    # 当前 pitch 定义下，向前加速对应负 pitch，向后/减速对应正 pitch。
    theta_ref = -torch.atan(a_des / 9.81)
    return torch.clamp(
        theta_ref,
        min=-self.cfg.rewards.pitch_ref_max_angle,
        max=self.cfg.rewards.pitch_ref_max_angle,
    )

  def _reward_pitch_ref(self):
    """ 奖励实际 pitch 接近期望加速度对应的参考 pitch。 """
    pitch = torch.asin(torch.clamp(-self.projected_gravity[:, 0], -1.0, 1.0))
    error = pitch - self._get_pitch_ref()
    return torch.exp(-torch.square(error) / self.cfg.rewards.pitch_ref_sigma)

  def _reward_zero_wheel_vel(self):
    """ 只在零速度零yaw命令下惩罚轮速，防止靠前后乱窜维持平衡。 """
    zero_command = (
        (torch.abs(self.commands[:, 0]) <= self.cfg.commands.zero_command_threshold)
        & (torch.abs(self.commands[:, 2]) <= self.cfg.commands.zero_command_threshold)
    )
    return torch.sum(torch.square(self.dof_vel), dim=1) * zero_command.float()

  def _reward_lin_vel_z(self):
    """ 惩罚机体的世界坐标系下z轴速度（不用基体坐标系是因为机器人在倾斜运动时，水平速度会有基体坐标系z轴分速度） """
    return torch.square(self.root_states[:, 9])

  def _yaw_tracking_score(self, error):
    """Exponentially score yaw-rate tracking using the configured sigma."""
    return torch.exp(-torch.square(error) / self.current_tracking_ang_sigma)

  def _reward_tracking_ang_vel(self):
    """ yaw 角速度跟踪；命令采样阶段已避免高速线速度叠加过大 yaw。 """
    self._init_curriculum_log_values()
    error = self.commands[:, 2] - self.base_ang_vel[:, 2]
    tracking = self._yaw_tracking_score(error)
    scale_factor = self.current_tracking_ang_scale / max(self.cfg.rewards.tracking_ang_scale_final, 1e-6)
    return tracking * scale_factor

  def _init_episode_metric_buffers(self):
    if hasattr(self, "episode_metric_sums"):
      return
    self.episode_metric_sums = {
      "lin_x_rmse": torch.zeros(self.num_envs, device=self.device),
      "cmd_x_abs": torch.zeros(self.num_envs, device=self.device),
      "base_x_abs": torch.zeros(self.num_envs, device=self.device),
      "cmd_x_mean": torch.zeros(self.num_envs, device=self.device),
      "base_x_mean": torch.zeros(self.num_envs, device=self.device),
      "cmd_base_sign_match": torch.zeros(self.num_envs, device=self.device),
      "cmd_active_count": torch.zeros(self.num_envs, device=self.device),
      "active_tracking_lin_x_vel": torch.zeros(self.num_envs, device=self.device),
      "active_cmd_x_abs": torch.zeros(self.num_envs, device=self.device),
      "active_base_x_abs": torch.zeros(self.num_envs, device=self.device),
      "active_base_x_progress": torch.zeros(self.num_envs, device=self.device),
      "active_lin_x_sq_error": torch.zeros(self.num_envs, device=self.device),
      "yaw_cmd_count": torch.zeros(self.num_envs, device=self.device),
      "yaw_cmd_base_sign_match": torch.zeros(self.num_envs, device=self.device),
      "yaw_cmd_action_sign_match": torch.zeros(self.num_envs, device=self.device),
      "yaw_tracking_ang_vel": torch.zeros(self.num_envs, device=self.device),
      "yaw_abs_error": torch.zeros(self.num_envs, device=self.device),
      "yaw_cmd_abs": torch.zeros(self.num_envs, device=self.device),
      "zero_cmd_count": torch.zeros(self.num_envs, device=self.device),
      "zero_base_x_abs": torch.zeros(self.num_envs, device=self.device),
      "zero_yaw_abs": torch.zeros(self.num_envs, device=self.device),
      "zero_wheel_vel": torch.zeros(self.num_envs, device=self.device),
      "pitch_ref_error": torch.zeros(self.num_envs, device=self.device),
      "pitch_ref_abs": torch.zeros(self.num_envs, device=self.device),
      "pitch_abs": torch.zeros(self.num_envs, device=self.device),
      "torque_sat_frac": torch.zeros(self.num_envs, device=self.device),
      "raw_action_abs": torch.zeros(self.num_envs, device=self.device),
      "executed_action_abs": torch.zeros(self.num_envs, device=self.device),
      "action_clip_frac": torch.zeros(self.num_envs, device=self.device),
      "action_near_limit_frac": torch.zeros(self.num_envs, device=self.device),
    }

  def compute_reward(self):
    super().compute_reward()
    self._init_episode_metric_buffers()

    lin_x_error = self.commands[:, 0] - self.base_lin_vel[:, 0]
    yaw_error = self.commands[:, 2] - self.base_ang_vel[:, 2]
    pitch = torch.asin(torch.clamp(-self.projected_gravity[:, 0], -1.0, 1.0))
    pitch_ref = self._get_pitch_ref()
    torque_limits = torch.clamp(self.torque_limits.unsqueeze(0), min=1e-6)

    self.episode_metric_sums["lin_x_rmse"] += torch.square(lin_x_error)
    self.episode_metric_sums["cmd_x_abs"] += torch.abs(self.commands[:, 0])
    self.episode_metric_sums["base_x_abs"] += torch.abs(self.base_lin_vel[:, 0])
    self.episode_metric_sums["cmd_x_mean"] += self.commands[:, 0]
    self.episode_metric_sums["base_x_mean"] += self.base_lin_vel[:, 0]
    commanded = torch.abs(self.commands[:, 0]) > self.cfg.commands.zero_command_threshold
    active = commanded.float()
    zero_command = (
        (~commanded)
        & (torch.abs(self.commands[:, 2]) <= self.cfg.commands.zero_command_threshold)
    ).float()
    command_sign = torch.sign(self.commands[:, 0])
    signed_base_vel = command_sign * self.base_lin_vel[:, 0]
    sign_match = signed_base_vel > 0.0
    tracking_reward = torch.exp(-torch.square(lin_x_error) / self.cfg.rewards.tracking_linx_sigma)
    # active_* 只统计非零线速度命令，用于判断速度课程是否真的学会了跟踪。
    self.episode_metric_sums["cmd_base_sign_match"] += (commanded & sign_match).float()
    self.episode_metric_sums["cmd_active_count"] += active
    self.episode_metric_sums["active_tracking_lin_x_vel"] += tracking_reward * active
    self.episode_metric_sums["active_cmd_x_abs"] += torch.abs(self.commands[:, 0]) * active
    self.episode_metric_sums["active_base_x_abs"] += torch.abs(self.base_lin_vel[:, 0]) * active
    self.episode_metric_sums["active_base_x_progress"] += torch.clamp(signed_base_vel, min=0.0) * active
    self.episode_metric_sums["active_lin_x_sq_error"] += torch.square(lin_x_error) * active
    yaw_commanded = (torch.abs(self.commands[:, 2]) > self.cfg.commands.zero_command_threshold).float()
    yaw_tracking_reward = self._yaw_tracking_score(yaw_error)
    self.episode_metric_sums["yaw_cmd_count"] += yaw_commanded
    yaw_response_match = self.commands[:, 2] * self.base_ang_vel[:, 2] > 0.0
    # Policy action[1] is the signed differential/yaw channel.
    yaw_action_match = self.commands[:, 2] * self.actions[:, 1] > 0.0
    self.episode_metric_sums["yaw_cmd_base_sign_match"] += yaw_response_match.float() * yaw_commanded
    self.episode_metric_sums["yaw_cmd_action_sign_match"] += yaw_action_match.float() * yaw_commanded
    self.episode_metric_sums["yaw_tracking_ang_vel"] += yaw_tracking_reward * yaw_commanded
    self.episode_metric_sums["yaw_abs_error"] += torch.abs(yaw_error) * yaw_commanded
    self.episode_metric_sums["yaw_cmd_abs"] += torch.abs(self.commands[:, 2]) * yaw_commanded
    # zero_* 只统计零线速度且零 yaw 命令，用于检查原地平衡时是否前后乱窜。
    self.episode_metric_sums["zero_cmd_count"] += zero_command
    self.episode_metric_sums["zero_base_x_abs"] += torch.abs(self.base_lin_vel[:, 0]) * zero_command
    self.episode_metric_sums["zero_yaw_abs"] += torch.abs(self.base_ang_vel[:, 2]) * zero_command
    self.episode_metric_sums["zero_wheel_vel"] += torch.mean(torch.abs(self.dof_vel), dim=1) * zero_command
    self.episode_metric_sums["pitch_ref_error"] += torch.abs(pitch - pitch_ref)
    self.episode_metric_sums["pitch_ref_abs"] += torch.abs(pitch_ref)
    self.episode_metric_sums["pitch_abs"] += torch.abs(pitch)
    self.episode_metric_sums["torque_sat_frac"] += torch.mean(
        (torch.abs(self.torques) > 0.95 * torque_limits).float(), dim=1
    )
    self.episode_metric_sums["raw_action_abs"] += self.raw_action_abs_step
    self.episode_metric_sums["executed_action_abs"] += torch.mean(torch.abs(self.actions), dim=1)
    self.episode_metric_sums["action_clip_frac"] += self.action_clip_frac_step
    self.episode_metric_sums["action_near_limit_frac"] += self.action_near_limit_frac_step

  def _pop_episode_metric_logs(self, env_ids):
    self._init_episode_metric_buffers()
    denom = torch.clamp(self.episode_length_buf[env_ids].float(), min=1.0)
    active = torch.clamp(self.episode_metric_sums["cmd_active_count"][env_ids], min=1.0)
    active_cmd_abs = self.episode_metric_sums["active_cmd_x_abs"][env_ids]
    logs = {}
    logs["cmd_base_sign_match"] = torch.mean(
        self.episode_metric_sums["cmd_base_sign_match"][env_ids] / active
    )
    logs["cmd_active_time_frac"] = torch.mean(
        self.episode_metric_sums["cmd_active_count"][env_ids] / denom
    )
    logs["active_tracking_lin_x_vel"] = torch.mean(
        self.episode_metric_sums["active_tracking_lin_x_vel"][env_ids] / active
    )
    logs["active_cmd_x_abs"] = torch.mean(active_cmd_abs / active)
    logs["active_base_x_abs"] = torch.mean(
        self.episode_metric_sums["active_base_x_abs"][env_ids] / active
    )
    logs["active_progress_ratio"] = (
        torch.sum(self.episode_metric_sums["active_base_x_progress"][env_ids])
        / torch.clamp(torch.sum(active_cmd_abs), min=1e-6)
    )
    logs["active_lin_x_rmse"] = torch.mean(torch.sqrt(
        self.episode_metric_sums["active_lin_x_sq_error"][env_ids] / active
    ))
    yaw_active = torch.clamp(self.episode_metric_sums["yaw_cmd_count"][env_ids], min=1.0)
    logs["yaw_cmd_time_frac"] = torch.mean(
        self.episode_metric_sums["yaw_cmd_count"][env_ids] / denom
    )
    logs["yaw_cmd_base_sign_match"] = torch.mean(
        self.episode_metric_sums["yaw_cmd_base_sign_match"][env_ids] / yaw_active
    )
    logs["yaw_cmd_action_sign_match"] = torch.mean(
        self.episode_metric_sums["yaw_cmd_action_sign_match"][env_ids] / yaw_active
    )
    logs["yaw_tracking_ang_vel"] = torch.mean(
        self.episode_metric_sums["yaw_tracking_ang_vel"][env_ids] / yaw_active
    )
    logs["yaw_abs_error"] = torch.mean(
        self.episode_metric_sums["yaw_abs_error"][env_ids] / yaw_active
    )
    logs["yaw_cmd_abs"] = torch.mean(
        self.episode_metric_sums["yaw_cmd_abs"][env_ids] / yaw_active
    )
    zero = torch.clamp(self.episode_metric_sums["zero_cmd_count"][env_ids], min=1.0)
    logs["zero_cmd_time_frac"] = torch.mean(
        self.episode_metric_sums["zero_cmd_count"][env_ids] / denom
    )
    logs["zero_base_x_abs"] = torch.mean(
        self.episode_metric_sums["zero_base_x_abs"][env_ids] / zero
    )
    logs["zero_yaw_abs"] = torch.mean(
        self.episode_metric_sums["zero_yaw_abs"][env_ids] / zero
    )
    logs["zero_wheel_vel"] = torch.mean(
        self.episode_metric_sums["zero_wheel_vel"][env_ids] / zero
    )
    raw_active_keys = {
      "cmd_base_sign_match",
      "cmd_active_count",
      "active_tracking_lin_x_vel",
      "active_cmd_x_abs",
      "active_base_x_abs",
      "active_base_x_progress",
      "active_lin_x_sq_error",
      "yaw_cmd_count",
      "yaw_cmd_base_sign_match",
      "yaw_cmd_action_sign_match",
      "yaw_tracking_ang_vel",
      "yaw_abs_error",
      "yaw_cmd_abs",
      "zero_cmd_count",
      "zero_base_x_abs",
      "zero_yaw_abs",
      "zero_wheel_vel",
    }
    for key, values in self.episode_metric_sums.items():
      if key in raw_active_keys:
        values[env_ids] = 0.0
        continue
      mean_values = values[env_ids] / denom
      if key == "lin_x_rmse":
        mean_values = torch.sqrt(mean_values)
      logs[key] = torch.mean(mean_values)
      values[env_ids] = 0.0
    return logs

  def _init_curriculum_log_values(self):
    if hasattr(self, "last_curriculum_tracking_reward"):
      if not hasattr(self, "current_yaw_command_max"):
        self._init_yaw_curriculum_values()
      return
    zero = torch.tensor(0.0, device=self.device)
    self.last_curriculum_tracking_reward = zero
    self.last_curriculum_advanced = zero
    self.last_curriculum_level_match_frac = zero
    self.last_curriculum_speed_ratio = zero
    self.last_curriculum_lin_x_rmse = zero
    self.last_curriculum_sign_match = zero
    self.last_curriculum_active_time_frac = zero
    self.curriculum_tracking_sum = zero.clone()
    self.curriculum_cmd_x_abs_sum = zero.clone()
    self.curriculum_base_x_abs_sum = zero.clone()
    self.curriculum_lin_x_rmse_sum = zero.clone()
    self.curriculum_sign_match_sum = zero.clone()
    self.curriculum_active_time_frac_sum = zero.clone()
    self.curriculum_timeout_count = 0
    self.curriculum_success_sum = zero.clone()
    self.curriculum_episode_count = 0
    self.last_curriculum_timeout_rate = zero
    self.episode_start_command_x = torch.zeros(self.num_envs, device=self.device)
    self.episode_start_command_yaw = torch.zeros(self.num_envs, device=self.device)
    self._init_yaw_curriculum_values()

  def _init_yaw_curriculum_values(self):
    zero = torch.tensor(0.0, device=self.device)
    self.current_yaw_command_max = self.cfg.commands.yaw_curriculum_initial_max
    self.current_tracking_ang_scale = self.cfg.rewards.tracking_ang_scale_start
    self.current_tracking_ang_sigma = self.cfg.rewards.tracking_ang_sigma_start
    self.last_yaw_curriculum_tracking_reward = zero
    self.last_yaw_curriculum_abs_error = zero
    self.last_yaw_curriculum_active_time_frac = zero
    self.last_yaw_curriculum_advanced = zero
    self.yaw_curriculum_tracking_sum = zero.clone()
    self.yaw_curriculum_abs_error_sum = zero.clone()
    self.yaw_curriculum_active_time_frac_sum = zero.clone()
    self.yaw_curriculum_timeout_count = 0

  def _sync_yaw_curriculum_params(self):
    if not self.cfg.commands.yaw_curriculum:
      self.current_yaw_command_max = max(
          abs(self.command_ranges["ang_vel_yaw"][0]),
          abs(self.command_ranges["ang_vel_yaw"][1]),
      )
      self.current_tracking_ang_scale = self.cfg.rewards.tracking_ang_scale_final
      self.current_tracking_ang_sigma = self.cfg.rewards.tracking_ang_sigma
      return

    start = self.cfg.commands.yaw_curriculum_initial_max
    end = self.cfg.commands.yaw_curriculum_max
    progress = (self.current_yaw_command_max - start) / max(end - start, 1e-6)
    progress = float(np.clip(progress, 0.0, 1.0))
    self.current_tracking_ang_scale = (
        self.cfg.rewards.tracking_ang_scale_start
        + progress * (self.cfg.rewards.tracking_ang_scale_final - self.cfg.rewards.tracking_ang_scale_start)
    )
    self.current_tracking_ang_sigma = (
        self.cfg.rewards.tracking_ang_sigma_start
        + progress * (self.cfg.rewards.tracking_ang_sigma - self.cfg.rewards.tracking_ang_sigma_start)
    )

  # ========== noise for the custom 16-D observation ==========

  def _get_noise_scale_vec(self, cfg):
    ns = cfg.noise.noise_scales
    nl = cfg.noise.noise_level
    nv = torch.zeros(self.num_obs, device=self.device)
    nv[:3] = ns.lin_vel * nl * self.obs_scales.lin_vel
    nv[3:6] = ns.ang_vel * nl * self.obs_scales.ang_vel
    nv[5] = ns.ang_vel * nl * self.cfg.normalization.yaw_obs_scale
    nv[6:9] = ns.gravity * nl
    nv[9:12] = 0.
    nv[12:14] = ns.dof_vel * nl * self.obs_scales.dof_vel
    nv[14:16] = 0.
    self.add_noise = self.cfg.noise.add_noise
    return nv

  # ========== actuator randomization + velocity controller ==========

  def _process_dof_props(self, props, env_id):
    props = super()._process_dof_props(props, env_id)
    # Isaac can import continuous URDF wheel joints with max-float drive stiffness.
    # Keep the simulator DOF in pure effort mode; our velocity-P law below computes torques.
    props["driveMode"].fill(self.cfg.asset.default_dof_drive_mode)
    props["stiffness"].fill(0.0)
    props["damping"].fill(0.0)
    return props

  def _init_actuator_rand_buffers(self):
    if hasattr(self, "motor_gain_scale"):
      return
    self.motor_gain_scale = torch.ones(self.num_envs, self.num_actions, device=self.device)
    self.motor_strength_scale = torch.ones(self.num_envs, self.num_actions, device=self.device)
    self.action_delay_mask = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
    self.delayed_actions = torch.zeros_like(self.actions)

  def _resample_actuator_props(self, env_ids):
    """

    """
    self._init_actuator_rand_buffers()
    if len(env_ids) == 0:
      return

    if self.cfg.domain_rand.randomize_actuator:
      gain_range = self.cfg.domain_rand.motor_gain_range
      strength_range = self.cfg.domain_rand.motor_strength_range
      self.motor_gain_scale[env_ids] = torch_rand_float(
          gain_range[0], gain_range[1], (len(env_ids), self.num_actions), device=self.device
      )
      self.motor_strength_scale[env_ids] = torch_rand_float(
          strength_range[0], strength_range[1], (len(env_ids), self.num_actions), device=self.device
      )
    else:
      self.motor_gain_scale[env_ids] = 1.0
      self.motor_strength_scale[env_ids] = 1.0

    if self.cfg.domain_rand.randomize_action_delay:
      delay_prob = self.cfg.domain_rand.action_delay_prob
      self.action_delay_mask[env_ids] = torch.rand(len(env_ids), 1, device=self.device) < delay_prob
    else:
      self.action_delay_mask[env_ids] = False
    self.delayed_actions[env_ids] = 0.0

  def _compute_torques(self, actions):
    """Map common/differential policy actions to left/right wheel targets."""
    self._init_actuator_rand_buffers()
    common_target = actions[:, 0] * self.cfg.control.action_scale
    differential_target = actions[:, 1] * self.cfg.control.differential_action_scale
    actions_scaled = torch.stack((
        common_target - differential_target,
        common_target + differential_target,
    ), dim=1)
    actions_scaled = torch.clamp(
        actions_scaled,
        min=-self.cfg.control.action_scale,
        max=self.cfg.control.action_scale,
    )
    p_gains = self.p_gains.unsqueeze(0) * self.motor_gain_scale
    d_gains = self.d_gains.unsqueeze(0) * self.motor_gain_scale

    if self.cfg.control.control_type == "V":
      torques = p_gains * (actions_scaled - self.dof_vel) \
              - d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt
    elif self.cfg.control.control_type == "T":
      torques = actions_scaled
    elif self.cfg.control.control_type == "P":
      torques = p_gains * (actions_scaled + self.default_dof_pos - self.dof_pos) - d_gains * self.dof_vel
    else:
      raise NameError(f"Unknown controller type: {self.cfg.control.control_type}")

    torques = torques * self.motor_strength_scale
    return torch.clip(torques, -self.torque_limits, self.torque_limits)

  # ========== termination / reset ==========

  def check_termination(self):
    """ 覆写：episode终结逻辑"" """
    if not hasattr(self, "fail_buf"):
      self.fail_buf = torch.zeros(self.num_envs, device=self.device)

    if len(self.termination_contact_indices) > 0:
      termination_contact_force = torch.norm(
          self.contact_forces[:, self.termination_contact_indices, :], dim=-1
      )
      base_contact_force = torch.max(termination_contact_force, dim=1)[0]
      contact = base_contact_force > 0.0
    else:
      base_contact_force = torch.zeros(self.num_envs, device=self.device)
      contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    pitch = torch.asin(torch.clamp(-self.projected_gravity[:, 0], -1.0, 1.0))
    pitch_fail = torch.abs(pitch) > self.cfg.domain_rand.termination_pitch_limit
    fail = contact | pitch_fail

    self.contact_fail_buf = contact
    self.pitch_fail_buf = pitch_fail
    self.current_pitch_abs_buf = torch.abs(pitch)
    self.base_contact_force_buf = base_contact_force

    grace_steps = int(self.cfg.domain_rand.termination_grace_s / self.dt)
    self.fail_buf *= fail
    self.fail_buf += fail

    self.fail_reset_buf = self.fail_buf > grace_steps
    self.time_out_buf = self.episode_length_buf >= self.max_episode_length
    self.reset_buf = self.fail_reset_buf | self.time_out_buf

  def reset_idx(self, env_ids):
    if len(env_ids) == 0:
      return
    if not hasattr(self, "fail_reset_buf"):
      self.fail_reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    if not hasattr(self, "contact_fail_buf"):
      self.contact_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
      self.pitch_fail_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
      self.current_pitch_abs_buf = torch.zeros(self.num_envs, device=self.device)
      self.base_contact_force_buf = torch.zeros(self.num_envs, device=self.device)
    self._init_curriculum_log_values()

    timeout_ids = env_ids[self.time_out_buf[env_ids]]
    if self.cfg.commands.curriculum or self.cfg.commands.yaw_curriculum:
      self.update_joint_command_curriculum(env_ids)
    if self.cfg.terrain.curriculum:
      if len(timeout_ids) > 0:
        self._update_terrain_curriculum(timeout_ids)
    metric_logs = self._pop_episode_metric_logs(env_ids)

    self._reset_dofs(env_ids)
    self._reset_root_states(env_ids)
    self._resample_actuator_props(env_ids)
    self._resample_commands(env_ids)
    self.episode_start_command_x[env_ids] = self.command_ranges["lin_vel_x"][1]
    self.episode_start_command_yaw[env_ids] = self.current_yaw_command_max

    self.last_actions[env_ids] = 0.
    self.last_dof_vel[env_ids] = 0.
    self.feet_air_time[env_ids] = 0.
    self.episode_length_buf[env_ids] = 0
    self.reset_buf[env_ids] = 1

    self.extras["episode"] = {}
    logged_reward_names = {
      "survive",
      "tracking_lin_x_vel",
      "tracking_ang_vel",
      "lin_x_error",
      "pitch_ref",
      "zero_wheel_vel",
      "lin_vel_z",
      "action_rate",
      "dof_acc",
      "torques",
      "termination",
    }
    for key in self.episode_sums.keys():
      if key in logged_reward_names:
        self.extras["episode"]["rew_" + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
      self.episode_sums[key][env_ids] = 0.

    if self.cfg.commands.curriculum:
      self.extras["episode"]["max_command_x"] = torch.tensor(self.command_ranges["lin_vel_x"][1], device=self.device)
    if self.cfg.terrain.curriculum:
      self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
    self.extras["episode"].update(metric_logs)
    self.extras["episode"]["curriculum_tracking_reward"] = self.last_curriculum_tracking_reward
    self.extras["episode"]["curriculum_advanced"] = self.last_curriculum_advanced
    self.extras["episode"]["curriculum_timeout_count"] = torch.tensor(
        float(self.curriculum_timeout_count), device=self.device
    )
    self.extras["episode"]["curriculum_level_match_frac"] = self.last_curriculum_level_match_frac
    self.extras["episode"]["curriculum_speed_ratio"] = self.last_curriculum_speed_ratio
    self.extras["episode"]["curriculum_lin_x_rmse"] = self.last_curriculum_lin_x_rmse
    self.extras["episode"]["curriculum_sign_match"] = self.last_curriculum_sign_match
    self.extras["episode"]["curriculum_active_time_frac"] = self.last_curriculum_active_time_frac
    self.extras["episode"]["curriculum_timeout_rate"] = self.last_curriculum_timeout_rate
    self.extras["episode"]["yaw_curriculum_tracking_reward"] = self.last_yaw_curriculum_tracking_reward
    self.extras["episode"]["yaw_curriculum_abs_error"] = self.last_yaw_curriculum_abs_error
    self.extras["episode"]["yaw_curriculum_active_time_frac"] = self.last_yaw_curriculum_active_time_frac
    self.extras["episode"]["yaw_curriculum_timeout_count"] = torch.tensor(
        float(self.yaw_curriculum_timeout_count), device=self.device
    )
    self.extras["episode"]["yaw_curriculum_advanced"] = self.last_yaw_curriculum_advanced
    self.extras["episode"]["yaw_command_max"] = torch.tensor(
        float(self.current_yaw_command_max), device=self.device
    )
    self.extras["episode"]["yaw_reward_scale"] = torch.tensor(
        float(self.current_tracking_ang_scale), device=self.device
    )
    self.extras["episode"]["yaw_tracking_sigma"] = torch.tensor(
        float(self.current_tracking_ang_sigma), device=self.device
    )

    self.extras["episode"]["reset_timeout_frac"] = torch.mean(self.time_out_buf[env_ids].float())
    self.extras["episode"]["reset_fail_frac"] = torch.mean(self.fail_reset_buf[env_ids].float())
    if self.cfg.env.send_timeouts:
      self.extras["time_outs"] = self.time_out_buf

  def update_joint_command_curriculum(self, env_ids):
    """在同一批完整 episode 上联合评估并推进 x/yaw 指令课程。"""
    if len(env_ids) == 0:
      return
    self._init_curriculum_log_values()
    self.last_curriculum_advanced = torch.tensor(0.0, device=self.device)
    self.last_yaw_curriculum_advanced = torch.tensor(0.0, device=self.device)
    current_command_x = self.command_ranges["lin_vel_x"][1]
    level_match = (
        (torch.abs(self.episode_start_command_x[env_ids] - current_command_x) < 1e-6)
        & (torch.abs(self.episode_start_command_yaw[env_ids] - self.current_yaw_command_max) < 1e-6)
    )
    self.last_curriculum_level_match_frac = torch.mean(level_match.float())
    env_ids = env_ids[level_match]
    if len(env_ids) == 0:
      return

    # Include failed episodes in the promotion gate. Tracking averages below
    # still require enough active command samples, but survivors alone cannot
    # make a harder level look successful.
    self.curriculum_success_sum += torch.sum(self.time_out_buf[env_ids].float())
    self.curriculum_episode_count += len(env_ids)
    self.last_curriculum_timeout_rate = self.curriculum_success_sum / max(
        self.curriculum_episode_count, 1
    )

    episode_steps = torch.clamp(self.episode_length_buf[env_ids].float(), min=1.0)
    active_steps = self.episode_metric_sums["cmd_active_count"][env_ids]
    yaw_steps = self.episode_metric_sums["yaw_cmd_count"][env_ids]
    active_time_frac = active_steps / episode_steps
    yaw_active_time_frac = yaw_steps / episode_steps
    evaluable = (
        (active_time_frac > self.cfg.commands.curriculum_min_active_time_frac)
        & (yaw_active_time_frac > self.cfg.commands.yaw_curriculum_min_active_time_frac)
    )
    env_ids = env_ids[evaluable]
    active_steps = active_steps[evaluable]
    yaw_steps = yaw_steps[evaluable]
    active_time_frac = active_time_frac[evaluable]
    yaw_active_time_frac = yaw_active_time_frac[evaluable]
    if len(env_ids) == 0:
      return

    active_steps = torch.clamp(active_steps, min=1.0)
    yaw_steps = torch.clamp(yaw_steps, min=1.0)
    active_tracking = self.episode_metric_sums["active_tracking_lin_x_vel"][env_ids] / active_steps
    active_cmd_x_abs_sum = self.episode_metric_sums["active_cmd_x_abs"][env_ids]
    active_progress_sum = self.episode_metric_sums["active_base_x_progress"][env_ids]
    active_lin_x_rmse = torch.sqrt(
        self.episode_metric_sums["active_lin_x_sq_error"][env_ids] / active_steps
    )
    sign_match = self.episode_metric_sums["cmd_base_sign_match"][env_ids] / active_steps
    yaw_tracking = self.episode_metric_sums["yaw_tracking_ang_vel"][env_ids] / yaw_steps
    yaw_abs_error = self.episode_metric_sums["yaw_abs_error"][env_ids] / yaw_steps

    # x/yaw 使用同一组 timeout episode 累计统计，但分别接受硬门槛判定。
    self.curriculum_tracking_sum += torch.sum(active_tracking)
    self.curriculum_cmd_x_abs_sum += torch.sum(active_cmd_x_abs_sum)
    self.curriculum_base_x_abs_sum += torch.sum(active_progress_sum)
    self.curriculum_lin_x_rmse_sum += torch.sum(active_lin_x_rmse)
    self.curriculum_sign_match_sum += torch.sum(sign_match)
    self.curriculum_active_time_frac_sum += torch.sum(active_time_frac)
    self.yaw_curriculum_tracking_sum += torch.sum(yaw_tracking)
    self.yaw_curriculum_abs_error_sum += torch.sum(yaw_abs_error)
    self.yaw_curriculum_active_time_frac_sum += torch.sum(yaw_active_time_frac)
    self.curriculum_timeout_count += len(env_ids)
    self.yaw_curriculum_timeout_count = self.curriculum_timeout_count

    count = max(self.curriculum_timeout_count, 1)
    self.last_curriculum_tracking_reward = self.curriculum_tracking_sum / count
    self.last_curriculum_speed_ratio = self.curriculum_base_x_abs_sum / torch.clamp(
        self.curriculum_cmd_x_abs_sum, min=1e-6
    )
    self.last_curriculum_lin_x_rmse = self.curriculum_lin_x_rmse_sum / count
    self.last_curriculum_sign_match = self.curriculum_sign_match_sum / count
    self.last_curriculum_active_time_frac = self.curriculum_active_time_frac_sum / count
    self.last_yaw_curriculum_tracking_reward = self.yaw_curriculum_tracking_sum / count
    self.last_yaw_curriculum_abs_error = self.yaw_curriculum_abs_error_sum / count
    self.last_yaw_curriculum_active_time_frac = self.yaw_curriculum_active_time_frac_sum / count

    if self.curriculum_timeout_count < self.cfg.commands.curriculum_min_timeouts:
      return

    if (
        self.last_curriculum_tracking_reward > self.cfg.commands.curriculum_lin_tracking_threshold
        and self.last_yaw_curriculum_tracking_reward > self.cfg.commands.curriculum_yaw_tracking_threshold
        and self.last_curriculum_timeout_rate > self.cfg.commands.curriculum_min_timeout_rate
        and self.last_curriculum_active_time_frac > self.cfg.commands.curriculum_min_active_time_frac
        and self.last_yaw_curriculum_active_time_frac > self.cfg.commands.yaw_curriculum_min_active_time_frac
    ):
      if self.cfg.commands.curriculum:
        self.command_ranges["lin_vel_x"][0] = np.clip(
            self.command_ranges["lin_vel_x"][0] - self.cfg.commands.curriculum_lin_step,
            -self.cfg.commands.max_curriculum,
            0.,
        )
        self.command_ranges["lin_vel_x"][1] = np.clip(
            self.command_ranges["lin_vel_x"][1] + self.cfg.commands.curriculum_lin_step,
            0.,
            self.cfg.commands.max_curriculum,
        )
      if self.cfg.commands.yaw_curriculum:
        self.current_yaw_command_max = float(np.clip(
            self.current_yaw_command_max + self.cfg.commands.yaw_curriculum_step,
            self.cfg.commands.yaw_curriculum_initial_max,
            self.cfg.commands.yaw_curriculum_max,
        ))
        self._sync_yaw_curriculum_params()
      self.last_curriculum_advanced = torch.tensor(1.0, device=self.device)
      self.last_yaw_curriculum_advanced = torch.tensor(1.0, device=self.device)

    self.curriculum_tracking_sum.zero_()
    self.curriculum_cmd_x_abs_sum.zero_()
    self.curriculum_base_x_abs_sum.zero_()
    self.curriculum_lin_x_rmse_sum.zero_()
    self.curriculum_sign_match_sum.zero_()
    self.curriculum_active_time_frac_sum.zero_()
    self.yaw_curriculum_tracking_sum.zero_()
    self.yaw_curriculum_abs_error_sum.zero_()
    self.yaw_curriculum_active_time_frac_sum.zero_()
    self.curriculum_timeout_count = 0
    self.yaw_curriculum_timeout_count = 0
    self.curriculum_success_sum.zero_()
    self.curriculum_episode_count = 0

  def _resample_commands(self, env_ids):
    """ 采样指令环节：特殊限制agent不会采样得到一个线速度和角速度同时都很大的指令 """
    self._init_curriculum_log_values()
    n = len(env_ids)
    if n == 0:
      return

    self.commands[env_ids, 0] = torch_rand_float(
        self.command_ranges["lin_vel_x"][0],
        self.command_ranges["lin_vel_x"][1],
        (n, 1),
        device=self.device,
    ).squeeze(1)
    self.commands[env_ids, 1] = torch_rand_float(
        self.command_ranges["lin_vel_y"][0],
        self.command_ranges["lin_vel_y"][1],
        (n, 1),
        device=self.device,
    ).squeeze(1)
    configured_yaw_max = max(abs(self.command_ranges["ang_vel_yaw"][0]), abs(self.command_ranges["ang_vel_yaw"][1]))
    yaw_range_max = min(configured_yaw_max, self.current_yaw_command_max)

    lin_speed_abs = torch.abs(self.commands[env_ids, 0])
    # 高速线速度下限制 yaw，相当于限制 v * yaw_rate 对应的横向加速度。
    # 低线速度/原地时不做该限制，让机器人能够覆盖完整的 yaw 课程范围。
    curvature_limited_yaw = torch.clamp(
        self.cfg.commands.max_lateral_acc / torch.clamp(lin_speed_abs, min=1e-6),
        max=yaw_range_max,
    )
    # 限制yaw
    yaw_limit = torch.where(
        lin_speed_abs <= self.cfg.commands.yaw_full_speed,
        torch.full_like(lin_speed_abs, yaw_range_max),
        curvature_limited_yaw,
    )
    # 直接在每个环境的可行区间内均匀采样，避免先按全范围采样再 clamp
    # 导致大量命令堆积在 +/-yaw_limit 边界。
    yaw_unit = torch_rand_float(-1.0, 1.0, (n, 1), device=self.device).squeeze(1)
    self.commands[env_ids, 2] = yaw_unit * yaw_limit
    self.commands[env_ids, :2] *= (
        torch.norm(self.commands[env_ids, :2], dim=1) > self.cfg.commands.zero_command_threshold
    ).unsqueeze(1)
    self.commands[env_ids, 2] *= (
        torch.abs(self.commands[env_ids, 2]) > self.cfg.commands.zero_command_threshold
    )

  def _quat_from_euler_xyz(self, roll, pitch, yaw):
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw

  def _reset_root_states(self, env_ids):
    n = len(env_ids)
    roll = torch.zeros(n, device=self.device)
    pitch = torch_rand_float(
        self.cfg.init_state.pitch_range[0],
        self.cfg.init_state.pitch_range[1],
        (n, 1),
        device=self.device,
    ).squeeze(1)
    yaw = torch_rand_float(
        self.cfg.init_state.yaw_range[0],
        self.cfg.init_state.yaw_range[1],
        (n, 1),
        device=self.device,
    ).squeeze(1)
    qx, qy, qz, qw = self._quat_from_euler_xyz(roll, pitch, yaw)

    self.root_states[env_ids, 0] = self.cfg.init_state.pos[0] + self.env_origins[env_ids, 0]
    self.root_states[env_ids, 1] = self.cfg.init_state.pos[1] + self.env_origins[env_ids, 1]
    self.root_states[env_ids, 2] = self.cfg.init_state.pos[2] + self.env_origins[env_ids, 2]
    self.root_states[env_ids, 3] = qx
    self.root_states[env_ids, 4] = qy
    self.root_states[env_ids, 5] = qz
    self.root_states[env_ids, 6] = qw
    self.root_states[env_ids, 7:13] = 0.0

    if hasattr(self, "fail_buf"):
      self.fail_buf[env_ids] = 0

    env_ids_int32 = env_ids.to(torch.int32)
    self.gym.set_actor_root_state_tensor_indexed(
        self.sim,
        gymtorch.unwrap_tensor(self.root_states),
        gymtorch.unwrap_tensor(env_ids_int32),
        len(env_ids),
    )
