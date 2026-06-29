"""
action_play.py: 发送指定速度指令，验证策略的速度跟踪效果
用法: python legged_gym/scripts/action_play.py --task=balancecar
"""
import os
import isaacgym
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
import numpy as np
import torch
def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 50)
    env_cfg.terrain.mesh_type = 'plane'
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.commands.resampling_time = 9999.

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)

    obs = env.get_observations()
    dt = env.dt
    cmd_vx = 0.0  # 目标速度 m/s
    cmd_wyaw = 6.28

    total_steps = int(20.0 / dt)
    for i in range(total_steps):
        env.commands[:, :3] = torch.tensor([cmd_vx, 0.0, cmd_wyaw], device=env.device)
        obs = env.get_observations()
        with torch.no_grad():
            action = policy(obs).detach()
        obs, _, _, _, _ = env.step(action)

        if i % 200 == 0:
            vx_mean = env.base_lin_vel[:, 0].mean().item()
            alive = (1 - env.reset_buf.float()).mean().item() * 100
            print(f"t={i*dt:.1f}s  cmd={cmd_vx:.1f}  vx_mean={vx_mean:.3f}  alive={alive:.0f}%")


if __name__ == '__main__':
    args = get_args()
    play(args)
