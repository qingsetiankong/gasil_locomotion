# Pure Go2 Locomotion

这个目录是一套面向后续二次改动的干净 `legged_gym` 风格 locomotion 训练骨架。

它保留了 `SLR` 的核心任务设计：

- Go2 的 reward 组合与权重
- command curriculum
- terrain curriculum
- 主要 domain randomization

它刻意去掉了 `SLR` 里不利于后续独立改动的部分：

- history encoder / latent policy
- triplet / transition prediction loss
- depth encoder 路径

另外我做了两个“纯净 baseline”取向的整理：

- 观测改成纯 proprio `48-dim`，不再把 history stack 喂给 policy
- reset 不再随机整机四元数和额外抬高 base，避免把 locomotion baseline 和 recovery 任务耦合在一起

## 目录

- `configs/`: 纯净配置与 Go2 任务参数
- `envs/`: 基于 SLR 环境逻辑的 Go2 locomotion env
- `modules/`: 普通 MLP actor-critic
- `algorithm/`, `runner/`: 纯 PPO 训练链路，以及 PASIST 的 PPO + SIL 训练链路
- `resources/`: Go2 URDF 和 mesh
- `train.py`: 训练入口
- `train_pasist.py`: GPU-first PASIST 训练入口

## 运行

在 `new/` 目录执行：

```bash
python train.py --headless
```

如果你要跑带自模仿 / 技能选择器 / 判别器的 PASIST 版本：

```bash
python train_pasist.py --headless
```

当前 `train_pasist.py` 的总奖励已经是纯 GPU 组合：

- `task reward`：四技能共享公式 + 不同 skill weights
- `SIL reward`：判别器分数 + DTW / confidence / warmup 权重
- `regularization reward`：KiRAS 风格的控制正则

PASIST 的正则项配置在：

- [go2_pasist_config.py](/media/ubuntu20/D/robotic/复现/isaacgym/new/configs/go2_pasist_config.py)

默认已经接上的 `regularization_weights` 包括：

- `action_rate_penalty_weight`
- `torque_penalty_weight`
- `delta_torque_penalty_weight`
- `joint_acceleration_penalty_weight`
- `angular_velocity_x_penalty_weight`
- `angular_velocity_z_penalty_weight`
- `linear_velocity_y_penalty_weight`

这些项都通过 runner 里的 transition 张量在 GPU 上重算，不会走 CPU / NumPy。

另外，`train_pasist.py` 启动时会先给 `SILBuffer` 每个 skill 填一条由该 skill 的 `target pose` 直接复制出来的初始化轨迹。

- 开关：`bootstrap_target_pose_trajectories`
- 长度：`bootstrap_trajectory_length`
- 初始分数：`bootstrap_assessment_score`

默认这是一条静态重复序列，只是为了让每个 skill 的 buffer 一开始就不是空的；后续真实采样到的高分轨迹会自然把它替换掉。

## Target Pose 语义

`new/` 里现在把“外部 target pose 文件”和“内部 imitation 观测”明确分开了：

- 外部 `target pose` 文件：`12D absolute joint angles`
- 内部 `imitation_obs`：`14D = [base_height(1), joint_pos_rel(12), skill_id(1)]`

这意味着：

- `DTW` 只比较 `12D absolute joints`
- `pose reward` 也只比较当前关节绝对角和目标关节绝对角
- `skill id` 不再从 `target pose` 文件里读取，而是来自 env 当前 skill
- `base height reward` 单独来自 `skill_base_height_targets`

兼容性上，环境仍然能读取旧的 `14D` target pose 文件，但会自动截出中间的 `12D joints`；新生成的 pose 文件建议统一保存成 `12D absolute joints`。

## 小显存切换

`new/` 里现在带了一套可切换的 batch 预设，专门给小显存机器用。

纯净 locomotion 入口看这里：

- [go2_pure_config.py](/media/ubuntu20/D/robotic/复现/isaacgym/new/configs/go2_pure_config.py)

PASIST 入口看这里：

- [go2_pasist_config.py](/media/ubuntu20/D/robotic/复现/isaacgym/new/configs/go2_pasist_config.py)

你主要改这一个字段：

```python
class runtime:
    batch_profile = "default"
```

目前支持 4 种模式：

- `default`: 默认大 batch，适合显存比较充足的机器。
- `small_vram`: 降低 `num_envs`，增大 `num_mini_batches`，适合中小显存显卡。
- `tiny_vram`: 更激进地减小 rollout / update batch，适合笔记本或很小显存。
- `custom`: 不套预设，完全使用你自己手改的数值。

如果你想直接切小显存版本，最简单就是：

```python
class runtime:
    batch_profile = "small_vram"
```

如果你还想自己细调，先切到：

```python
class runtime:
    batch_profile = "custom"
```

然后手改这些值：

- `env.num_envs`
- `runner.num_steps_per_env`
- `algorithm.num_mini_batches`
- `pasist.discriminator_batch_size`：仅 `train_pasist.py` 使用
- `pasist.sil_buffer_capacity_per_skill`：仅 `train_pasist.py` 使用

当前预设思路是：

- `num_envs` 越小，rollout buffer 越省显存
- `num_mini_batches` 越大，单次 PPO update 的 batch 越小
- `discriminator_batch_size` 越小，PASIST 判别器更新越省显存
- `sil_buffer_capacity_per_skill` 越小，GPU 上的 expert buffer 占用越低

常用参数：

```bash
python train.py --headless --num_envs 4096 --max_iterations 5000
python train.py --headless --flat_terrain
python train.py --headless --rl_device cuda:0
python train_pasist.py --headless --num_envs 4096 --max_iterations 5000
```

训练启动时会打印当前生效的 batch 配置，例如：

```text
[INFO] Batch profile: small_vram (num_envs=1024, num_steps_per_env=24, num_mini_batches=8)
```

如果第一次真正加载 `isaacgym.gymtorch` 时提示缺少 `ninja`，需要先在你的 Isaac Gym 训练环境里补上 `ninja`。训练入口已经自动把 `TORCH_EXTENSIONS_DIR` 指到了 `/tmp/torch_extensions`，避免默认缓存目录只读导致的扩展编译锁文件错误。

## 关键差异

- 任务行为尽量对齐 `SLR` 的 reward/curriculum，而不是复用当前仓库里 PASIST 的 one-hot / imitation 逻辑。
- 算法部分是普通 PPO + MLP actor-critic，更适合作为你后续继续加模块的基线。
- `train_pasist.py` 在这条干净 baseline 上补回了 PASIST 的 GPU 版自模仿链路：
  `SkillSelector + TrajectorySelector + SILBuffer + Discriminator`。
