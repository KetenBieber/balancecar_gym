# Balancecar TensorBoard 指标判读

这份文档用于快速判断 balancecar 训练是否在变好、卡住或学坏。下面的阈值是当前任务配置下的经验参考，不是硬标准；最好同时看趋势和多个指标的组合。

当前观测对 yaw 使用独立缩放：`base_yaw_rate` 和 `yaw_command` 均乘以 `1/(2π)≈0.1592`，使最终 `±2π rad/s` 范围归一化到约 `±1`；roll/pitch 角速度仍使用 LeggedGym 默认的 `0.25`。

策略观测现为 16 维：机体线速度 3、角速度 3、投影重力 3、命令 3、轮速 2、上一动作 2。连续轮关节的绝对角度不参与观测，因为它无界累积、没有任务相关的绝对零点，并会造成训练与部署的非平稳差异。

策略的两个动作不是左右轮命令，而是 `[common, differential]`：`common` 负责前进与平衡，`differential` 负责 yaw。执行前转换为 `left=common*38.327-differential*15.5436`、`right=common*38.327+differential*15.5436`，再限幅到电机空载轮速。差模动作 `±1` 对应理想 `±2π rad/s` yaw；观测中的“上一动作”也采用这一语义。

## 总览指标

### `Train/mean_reward`

平均 episode reward。整体上升通常是好事，但它可能被 survive、termination、任务奖励共同影响，不能单独判断是否会跟踪速度。

健康趋势：
- 早期从负值逐渐上升。
- 中后期不应长期大幅回落。

风险信号：
- reward 上升但 `active_progress_ratio` 很低：可能学会了“活着但不追速度”。
- reward 先升后持续掉：可能课程过难、探索不足或奖励项冲突。

### `Train/mean_episode_length`

平均存活步数。当前策略周期为 `0.02 s`（50 Hz），10 秒 episode 的 `max_episode_length` 约为 500；越接近该值越好。

健康趋势：
- 早期快速从几十步上升到几百步。
- 稳定策略应逐渐接近 `max_episode_length`。

风险信号：
- 长期低于约 250 步：基础平衡仍然较差。
- 曾经很高后明显下降：策略退化或新任务压力过大。

### `Episode/reset_timeout_frac`

reset 中因为 timeout 正常结束的比例。越高越好。

参考：
- `> 0.7`：存活基本稳定。
- `0.2 ~ 0.7`：部分 episode 能撑住，但仍不稳。
- `< 0.2`：大多数 episode 失败终止。

### `Episode/reset_fail_frac`

reset 中因为摔倒、接触、pitch 超限等失败结束的比例。越低越好。

参考：
- `< 0.2`：稳定性较好。
- `0.2 ~ 0.6`：还在学平衡。
- `> 0.8`：主要问题仍是生存/姿态稳定。

## 线速度跟踪

### `Episode/max_command_x`

当前 x 速度课程上限。初始为 `0.15 m/s`，课程推进后逐步增大。

健康趋势：
- 在低速跟踪稳定后逐步上升。

风险信号：
- 长时间停在 `0.15`：说明低速跟踪还没达标，课程不应推进。

### `Episode/active_tracking_lin_x_vel`

非零 x 速度命令下的指数跟踪奖励，范围大致为 `0 ~ 1`。

参考：
- `> 0.8`：跟踪很好，可考虑推进课程。
- `0.4 ~ 0.8`：有跟踪能力但不够稳。
- `< 0.3`：基本没跟好。

### `Episode/active_progress_ratio`

非零 x 命令下，实际朝命令方向的速度积分 / 命令速度积分。它回答“到底有没有往命令方向动”。

参考：
- `> 0.7`：实际速度幅值接近命令，方向也较对。
- `0.4 ~ 0.7`：开始会追，但还偏弱。
- `< 0.3`：大概率仍在保守或乱动。

### `Episode/active_lin_x_rmse`

非零 x 命令下的线速度 RMSE，单位约为 `m/s`。越低越好。

参考：
- `< 0.06`：低速跟踪很好。
- `0.06 ~ 0.12`：可用但还不稳。
- `> 0.12`：误差偏大。

### `Episode/cmd_base_sign_match`

非零 x 命令下，实际速度方向和命令方向一致的比例。越高越好。

参考：
- `> 0.85`：方向基本正确。
- `0.6 ~ 0.85`：方向有时错。
- `< 0.6`：策略还没理解命令方向。

### `Episode/active_cmd_x_abs` 和 `Episode/active_base_x_abs`

分别是 active 阶段平均命令速度幅值和实际速度幅值。

判读方法：
- `active_base_x_abs` 应逐渐接近 `active_cmd_x_abs`。
- 如果 `active_cmd_x_abs` 明显大于 `active_base_x_abs`，说明策略偏保守或动力输出不足。
- 如果 `active_base_x_abs` 高但 `cmd_base_sign_match` 低，说明速度有了但方向乱。

## Yaw 跟踪与 Yaw 课程

当前训练让线速度与 yaw 从一开始就在同一策略中学习，主奖励固定保持 `2:1`。课程不再使用可相互补偿的联合分数；x tracking 与 yaw tracking 必须各自超过门槛，才同步扩大两种命令范围。yaw sigma 随命令上限从 `π` 扩到 `2π rad/s`，由 `0.5` 收紧至 `0.05`；最终 `0.70` 课程分数对应约 `0.134 rad/s` 的典型误差。

### `Episode/yaw_command_max`

当前 yaw 命令采样上限。初始 `π rad/s`（半圈/秒），最终目标 `2π rad/s`（1圈/秒）。

健康趋势：
- 低速 yaw 跟踪稳定后逐步上升。

风险信号：
- 长期不升：分别检查 x/yaw curriculum tracking，任一项不达标都会阻止推进。
- 升得太快后 episode length 掉：yaw 课程过急。

### `Episode/yaw_reward_scale`

当前 yaw 跟踪有效权重。为保持 evoBOT 的线/角速度 `2:1` 比例，当前全程固定为 `2.0`，对应线速度权重 `4.0`。

判读方法：
- 应全程保持 `2.0`；变化通常说明混用了旧配置或旧checkpoint。

### `Episode/yaw_tracking_sigma`

当前 yaw 指数跟踪奖励的 sigma。初始为 `0.5`，随 yaw 课程逐步收紧，最终为 `0.05`。

判读方法：
- 初期较大以保留大误差区梯度，课程推进时应逐步下降到 `0.05`。

### `Episode/yaw_tracking_ang_vel`

非零 yaw 命令下的 yaw 指数跟踪奖励，范围大致为 `0 ~ 1`。

参考：
- `> 0.70`：满足当前 yaw 课程推进门槛。
- `0.60 ~ 0.70`：已有能力，但还不能推进课程。
- `0.35 ~ 0.60`：有学习迹象但不稳。
- `< 0.35`：yaw 基本没跟上。

### `Episode/yaw_abs_error`

非零 yaw 命令下的平均 yaw 角速度绝对误差，单位 `rad/s`。越低越好。

### `Episode/yaw_cmd_base_sign_match`

非零 yaw 命令下，实际机体 yaw 角速度与命令同号的时间比例。接近 `1` 表示转向方向正确；长期低于 `0.5` 应优先排查 yaw 观测符号或轮子映射，而不是继续调奖励。

### `Episode/yaw_cmd_action_sign_match`

非零 yaw 命令下，策略差模动作 `action[1]` 与 yaw 命令同号的时间比例。该指标高但实际 yaw 符号一致率低，说明执行器/模型符号可能不一致；两者都低则说明策略尚未学会正确差动。

参考：
- `< 0.2`：较好。
- `0.2 ~ 0.4`：可接受。
- `> 0.5`：误差偏大。

### `Episode/yaw_cmd_abs`

active yaw 命令幅值。它帮助判断 yaw 误差是在什么难度下发生的。

yaw 会根据当前 x 命令先计算横向加速度约束，再直接在每个环境的
`[-yaw_limit, yaw_limit]` 内均匀采样；不会再因事后截断而在边界堆积。
当前可行域按 `yaw_limit=π/|v_cmd|` 缩放并限幅到 `2π`：`|v|<=0.5 m/s`
时允许完整 `2π rad/s`，`|v|=0.75 m/s` 时允许约 `4.19 rad/s`，最终
最高线速度 `1.0 m/s` 时仍允许 `π rad/s`。

判读方法：
- `yaw_abs_error` 必须结合 `yaw_cmd_abs` 看。
- 小命令下误差大，说明 yaw 基础能力差。
- 大命令下误差大，可能只是课程难度变高。

### `Episode/yaw_curriculum_tracking_reward`

yaw curriculum 用来决定推进的累计跟踪指标。

参考：
- 必须超过 `curriculum_yaw_tracking_threshold=0.70`。
- x 的高分不能补偿这一项。

## 姿态与 Pitch Reference

### `Episode/pitch_ref_abs`

参考 pitch 的平均绝对值。它来自：

```text
a_des = kv * (v_cmd - v)
theta_ref = -atan(a_des / g)
```

判读方法：
- 低速阶段通常不应很大。
- 如果长期很大，说明速度误差大，系统一直在要求加速/减速。

### `Episode/pitch_abs`

实际 pitch 平均绝对值。越小通常越稳，但加速/减速时允许一定倾角。

参考：
- `< 0.10 rad`：较稳。
- `0.10 ~ 0.25 rad`：有明显倾斜，但可能仍正常。
- `> 0.30 rad`：姿态压力较大，容易接近失败。

### `Episode/pitch_ref_error`

实际 pitch 和参考 pitch 的平均绝对误差。越低越好。当前 `pitch_ref_sigma=0.0025`，约对应 `0.05 rad` 的误差尺度。

参考：
- `< 0.04 rad`：姿态参考跟得较好。
- `0.04 ~ 0.08 rad`：有跟随但仍偏松。
- `> 0.10 rad`：参考姿态和实际运动差异较大，可能在摇晃求生或 reward 冲突。

## 零命令站稳

这些指标只统计 `x_cmd ~= 0` 且 `yaw_cmd ~= 0` 的阶段。

### `Episode/zero_cmd_time_frac`

episode 中零命令时间比例。它太低时，零命令指标代表性不足。

### `Episode/zero_base_x_abs`

零命令下底盘 x 速度绝对值。越低越好。

参考：
- `< 0.02 m/s`：原地站得较稳。
- `0.02 ~ 0.05 m/s`：有轻微漂移。
- `> 0.05 m/s`：零命令下仍在明显前后乱动。

### `Episode/zero_yaw_abs`

零命令下 yaw 角速度绝对值。越低越好。

参考：
- `< 0.05 rad/s`：安静。
- `0.05 ~ 0.15 rad/s`：轻微转动。
- `> 0.15 rad/s`：原地 yaw 不稳。

### `Episode/zero_wheel_vel`

零命令下轮速绝对值。越低越好。

判读方法：
- 如果 `zero_base_x_abs` 低但 `zero_wheel_vel` 高，说明它可能靠轮子前后小幅乱滚维持平衡。
- 如果二者都高，零命令站稳能力差。

## 动力与动作正则

### `Episode/raw_action_abs` 和 `Episode/executed_action_abs`

分别是 PPO 高斯策略采样出的原始动作幅值，以及经过 `clip_actions` 截断后实际送入控制器的动作幅值。二者长期存在明显差距，说明动作截断正在改变策略采样结果。

### `Episode/action_clip_frac`

原始动作超出 `[-clip_actions, clip_actions]` 的比例。这是判断硬截断是否实质影响训练的直接指标；接近 0 时，修改截断范围不会改变环境实际执行的动作。

### `Episode/action_near_limit_frac`

原始动作幅值超过动作上限 95% 的比例。它用于在真正发生截断前观察策略是否正在向边界聚集。

### `Episode/torque_sat_frac`

力矩接近饱和的比例。越低越好，但完全为 0 不一定好。

参考：
- `< 0.05`：通常没明显动力饱和。
- `0.05 ~ 0.2`：偶尔接近极限，需要结合摔倒率看。
- `> 0.2`：动力或控制器可能经常饱和。

判读方法：
- 速度追不上且 `torque_sat_frac` 很低：通常不是电机不够，而是策略不敢/不会输出。
- 速度追不上且 `torque_sat_frac` 很高：可能动力、action_scale、PD gain 或命令难度有问题。

### `Policy/mean_noise_std`

策略探索噪声标准差。

参考：
- 早期较高是正常的。
- 后期过低且任务没学好，可能卡在局部最优。

风险信号：
- `mean_noise_std < 0.02` 且 `active_progress_ratio` 仍低：策略可能已经不怎么探索，继续训练收益有限。

### `Loss/learning_rate`

PPO 当前学习率。resume 旧模型时要特别注意。

风险信号：
- fresh run 早期学习率已经很低：可能加载了旧 optimizer 状态。
- reward 改动较大后继续 resume，低学习率和低噪声会让策略很难适应。

## Reward 分项

### `Episode/rew_tracking_lin_x_vel`

非零 x 命令下的线速度指数跟踪奖励贡献。零 x 命令不会获得这一项，避免原地不动依靠零命令样本抬高总回报；该指标应随 active 速度跟踪改善而上升。

### `Episode/rew_lin_x_error`

当前配置已禁用该项，避免惩罚两轮倒立摆起步所需的短暂反向预摆；fresh run 不应再产生这个 tag。

### `Episode/rew_tracking_ang_vel`

yaw 跟踪奖励贡献。当前实现会受到 yaw curriculum scale factor 影响。

### `Episode/rew_pitch_ref`

参考 pitch 奖励贡献。上升通常说明姿态更接近期望加速度脚手架。

### `Episode/rew_zero_wheel_vel`

零命令轮速惩罚，越接近 0 越好。

### `Episode/rew_action_rate`、`Episode/rew_dof_acc`、`Episode/rew_torques`

分别记录动作变化、轮加速度和转矩正则项的奖励贡献。它们应为小幅负值；若绝对值接近或超过速度任务奖励，说明正则项正在压制运动。

### `Episode/rew_termination`

失败终止惩罚，越接近 0 越好。

### `Episode/rew_survive`

每步存活奖励。它上升通常只是 episode 变长，不代表速度跟踪已经学好。

## 课程推进指标

### `Episode/curriculum_tracking_reward`

联合课程中 x 速度使用的 active 跟踪累计指标。

参考：
- 必须超过 `curriculum_lin_tracking_threshold=0.75`。
- yaw 的高分不能补偿这一项。

### `Episode/curriculum_speed_ratio`

x 速度课程使用的实际速度进度比例。

参考：
- `> 0.55`：表示实际线速度已明显响应命令，但它现在是诊断指标而非独立门槛。
- `< 0.3`：通常说明还没真正追速度。

### `Episode/curriculum_sign_match`

x 速度课程使用的方向匹配率。

参考：
- `> 0.75`：方向控制较好，但它现在是诊断指标而非独立门槛。
- `< 0.6`：方向控制仍弱。

### `Episode/curriculum_lin_x_rmse`

x 速度课程使用的 RMSE。

参考：
- `< 0.12`：线速度误差较低，但它现在是诊断指标而非独立门槛。
- 如果 tracking reward 高但 RMSE 也高，要优先相信 RMSE。

### `Episode/curriculum_timeout_count`

同时具有足够 x/yaw 有效命令、并进入联合课程判定的 timeout episode 数量。`yaw_curriculum_timeout_count` 与它使用同一个样本窗口。

判读方法：
- 未达到 `curriculum_min_timeouts` 前，不会推进。
- 长期很低说明 episode 很少 timeout，还是生存问题。

### `Episode/curriculum_timeout_rate`

当前课程等级所有 reset episode 中正常 timeout 的比例，失败 episode 也计入分母。课程晋级要求该值大于 `0.90`，防止只统计幸存者造成难度虚假推进。

### `Episode/curriculum_advanced`

x/yaw 联合课程是否在该次日志中推进。推进时 `yaw_curriculum_advanced` 也应为 `1`。

参考：
- 偶尔为 `1` 表示刚推进。
- 长期为 `0` 不一定坏，要结合其他课程指标看。

## 常见模式诊断

### 能活但不追速度

典型特征：
- `mean_episode_length` 上升。
- `reset_timeout_frac` 上升。
- `active_progress_ratio < 0.4`。
- `active_tracking_lin_x_vel < 0.5`。

处理方向：
- 检查速度 reward 是否被 yaw、survive 或姿态项盖住。
- 检查 `mean_noise_std` 是否过低。
- 检查是否 resume 了旧 optimizer。

### 一直摔

典型特征：
- `reset_fail_frac > 0.8`。
- `mean_episode_length` 长期很低。
- `pitch_abs` 或 `pitch_ref_error` 偏大。

处理方向：
- 降低 yaw 初始难度。
- 减轻 push/domain randomization。
- 放宽 pitch_ref 或降低 pitch_ref_accel_gain。

### 速度方向经常错

典型特征：
- `cmd_base_sign_match < 0.6`。
- `active_base_x_abs` 不低，但 `active_progress_ratio` 低。

处理方向：
- 检查命令、base velocity 坐标系和 pitch 符号。
- 检查 reward 是否缺少方向约束。

### Yaw 抢主任务

典型特征：
- `yaw_tracking_ang_vel` 有改善，但 `active_progress_ratio` 下降。
- `pitch_abs` 上升，episode length 下降。

处理方向：
- 降低 yaw curriculum 初始范围或 scale。
- 检查固定的线/角速度 `2:1` 奖励比例是否被辅助奖励盖住。

### 课程不推进

典型特征：
- `curriculum_advanced = 0`。
- `max_command_x` 长期不变。

判断顺序：
1. 看 `curriculum_timeout_count` 是否足够。
2. 看 `curriculum_tracking_reward` 是否超过 `0.75`。
3. 看 `yaw_curriculum_tracking_reward` 是否超过 `0.70`。
4. 用 speed ratio、sign match 和 RMSE 辅助判断具体运动质量。

课程不推进通常不是 bug，而是当前基础任务没有达到标准。
