from __future__ import annotations

import numpy as np
import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse

from envs.legged_robot import LeggedRobot


class PasistLeggedRobot(LeggedRobot):
    imitation_obs_dim = 14
    target_joint_pose_dim = 12
    policy_proprio_dim = 45
    base_critic_proprio_dim = 48
    critic_num_feet = 4
    critic_num_actions = 12

    def __init__(
        self,
        cfg,
        sim_params,
        physics_engine,
        sim_device,
        headless,
    ):
        self.pasist_cfg = cfg.pasist
        self._critic_privileged_features = {
            key: bool(value)
            for key, value in getattr(self.pasist_cfg, "critic_privileged_features", {}).items()
        }
        self._critic_contact_force_threshold = float(
            getattr(self.pasist_cfg, "critic_contact_force_threshold", 1.0)
        )
        self.critic_proprio_dim = (
            self.base_critic_proprio_dim
            + self._compute_critic_extra_dim()
        )
        self._skill_names = [str(name) for name in self.pasist_cfg.skill_names]
        if not self._skill_names:
            raise ValueError("pasist.skill_names must not be empty")
        self._skill_onehot_map_cpu = torch.as_tensor(
            self.pasist_cfg.skill_onehot_map,
            dtype=torch.float32,
        )
        if self._skill_onehot_map_cpu.ndim != 2:
            raise ValueError("pasist.skill_onehot_map must be a 2D table")
        if int(self._skill_onehot_map_cpu.shape[0]) != len(self._skill_names):
            raise ValueError("skill_onehot_map rows must match skill_names")
        self._command_dim = int(self._skill_onehot_map_cpu.shape[1])
        self._velocity_range = (
            float(self.pasist_cfg.velocity_range[0]),
            float(self.pasist_cfg.velocity_range[1]),
        )
        self._target_pose_paths = [str(path) for path in self.pasist_cfg.target_pose_paths]
        if len(self._target_pose_paths) != len(self._skill_names):
            raise ValueError("target_pose_paths must match skill_names")
        cfg.env.num_observations = self.policy_proprio_dim + self._command_dim
        cfg.env.num_privileged_obs = self.critic_proprio_dim + self._command_dim
        cfg.env.num_actions = 12
        self.skill_selector = None
        super().__init__(
            cfg=cfg,
            sim_params=sim_params,
            physics_engine=physics_engine,
            sim_device=sim_device,
            headless=headless,
        )

    @property
    def num_skills(self) -> int:
        return len(self._skill_names)

    @property
    def command_dim(self) -> int:
        return self._command_dim

    @property
    def skill_names(self) -> list[str]:
        return list(self._skill_names)

    @property
    def velocity_range(self) -> tuple[float, float]:
        return self._velocity_range

    def _compute_critic_extra_dim(self) -> int:
        extra_dim = 0
        if self._critic_privileged_features.get("base_height", False):
            extra_dim += 1
        if self._critic_privileged_features.get("feet_contact", False):
            extra_dim += self.critic_num_feet
        if self._critic_privileged_features.get("feet_height", False):
            extra_dim += self.critic_num_feet
        if self._critic_privileged_features.get("torques", False):
            extra_dim += self.critic_num_actions
        return extra_dim

    def _init_buffers(self):
        super()._init_buffers()
        self._skill_onehot_map = self._skill_onehot_map_cpu.to(device=self.device)
        self.target_pose_bank = self._load_target_pose_bank()
        self.current_skill_ids = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self.current_command_onehots = torch.zeros(
            self.num_envs,
            self.command_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.current_command_onehots[:] = self._skill_onehot_map[0]
        self.imitation_obs_buf = torch.zeros(
            self.num_envs,
            self.imitation_obs_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_imitation_obs = torch.zeros_like(self.imitation_obs_buf)
        self.transition_command_onehot = torch.zeros_like(self.current_command_onehots)
        self.transition_skill_ids = torch.zeros_like(self.current_skill_ids)
        self.transition_commands = torch.zeros(
            self.num_envs,
            3,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_base_lin_vel = torch.zeros(
            self.num_envs,
            3,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_base_ang_vel = torch.zeros(
            self.num_envs,
            3,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_projected_gravity = torch.zeros(
            self.num_envs,
            3,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_base_height = torch.zeros(
            self.num_envs,
            1,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_feet_contact = torch.zeros(
            self.num_envs,
            len(self.feet_indices),
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_actions = torch.zeros(
            self.num_envs,
            self.num_actions,
            dtype=torch.float32,
            device=self.device,
        )
        self.transition_previous_actions = torch.zeros_like(self.transition_actions)
        self.transition_dof_vel = torch.zeros_like(self.dof_vel)
        self.transition_previous_dof_vel = torch.zeros_like(self.dof_vel)
        self.transition_torques = torch.zeros_like(self.torques)
        self.transition_previous_torques = torch.zeros_like(self.torques)
        self.transition_episode_length = torch.zeros(
            self.num_envs,
            1,
            dtype=torch.float32,
            device=self.device,
        )
        self.pasist_episode_task_returns = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.device,
        )

    def _load_target_pose_bank(self) -> torch.Tensor:
        poses = []
        for path in self._target_pose_paths:
            pose_array = np.load(path).astype(np.float32)
            if pose_array.ndim == 2:
                if pose_array.shape[0] < 1:
                    raise ValueError(f"target pose file is empty: {path}")
                pose_array = pose_array[0]
            pose = pose_array.reshape(-1)
            if pose.shape[0] == self.imitation_obs_dim:
                pose = pose[1:13]
            if pose.shape[0] != self.target_joint_pose_dim:
                raise ValueError(
                    f"target pose dim mismatch for {path}: "
                    f"expected {self.target_joint_pose_dim}, got {pose.shape[0]}"
                )
            poses.append(pose)
        return torch.as_tensor(
            np.stack(poses, axis=0),
            dtype=torch.float32,
            device=self.device,
        )

    def set_skill_selector(self, selector) -> None:
        self.skill_selector = selector

    def get_skill_selector_summary(self) -> dict[str, list[float]] | None:
        if self.skill_selector is None:
            return None
        return self.skill_selector.summary()

    def get_skill_ids(self) -> torch.Tensor:
        return self.current_skill_ids

    def get_command_onehot(self) -> torch.Tensor:
        return self.current_command_onehots

    def get_imitation_obs(self) -> torch.Tensor:
        return self.imitation_obs_buf

    def get_target_joint_pose_tensor(self, skill_ids: torch.Tensor | None = None) -> torch.Tensor:
        if skill_ids is None:
            return self.target_pose_bank
        return self.target_pose_bank[skill_ids.to(device=self.device, dtype=torch.long)]

    def get_target_pose_tensor(self, skill_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.get_target_joint_pose_tensor(skill_ids)

    def get_target_joint_pose(self, skill_id: int = 0) -> torch.Tensor:
        return self.target_pose_bank[int(skill_id)]

    def get_target_pose(self, skill_id: int = 0) -> torch.Tensor:
        return self.get_target_joint_pose(skill_id)

    def _sample_pasist_skills(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if self.skill_selector is not None and bool(self.pasist_cfg.use_skill_selector):
            sampled_skill_ids = self.skill_selector.sample_skill_ids(int(env_ids.numel()))
        else:
            sampled_skill_ids = torch.zeros(
                int(env_ids.numel()),
                dtype=torch.long,
                device=self.device,
            )
        self.current_skill_ids[env_ids] = sampled_skill_ids
        self.current_command_onehots[env_ids] = self._skill_onehot_map[sampled_skill_ids]

    def _build_imitation_obs(self) -> torch.Tensor:
        base_height = self.root_states[:, 2:3]
        joint_pos_rel = self.dof_pos - self.default_dof_pos
        skill_id = self.current_skill_ids.to(dtype=torch.float32).unsqueeze(-1)
        return torch.cat([base_height, joint_pos_rel, skill_id], dim=-1)

    def _build_critic_privileged_extras(self) -> torch.Tensor | None:
        extras = []

        if self._critic_privileged_features.get("base_height", False):
            extras.append(self._get_base_heights().unsqueeze(-1))

        if self._critic_privileged_features.get("feet_contact", False):
            feet_contact = (
                self.contact_forces[:, self.feet_indices, 2] > self._critic_contact_force_threshold
            ).to(dtype=torch.float32)
            extras.append(self.reindex_feet(feet_contact))

        if self._critic_privileged_features.get("feet_height", False):
            feet_height = self.feet_pos[:, :, 2] - self.root_states[:, 2:3]
            extras.append(self.reindex_feet(feet_height))

        if self._critic_privileged_features.get("torques", False):
            torque_limits = torch.clamp(self.torque_limits.unsqueeze(0), min=1.0e-6)
            normalized_torques = self.reindex(self.torques / torque_limits)
            extras.append(normalized_torques)

        if not extras:
            return None
        return torch.cat(extras, dim=-1)

    def _capture_transition_state(self) -> None:
        self.transition_imitation_obs = self._build_imitation_obs().clone()
        self.transition_command_onehot = self.current_command_onehots.clone()
        self.transition_skill_ids = self.current_skill_ids.clone()
        self.transition_commands = self.commands[:, :3].clone()
        self.transition_base_lin_vel = self.base_lin_vel.clone()
        self.transition_base_ang_vel = self.base_ang_vel.clone()
        self.transition_projected_gravity = self.projected_gravity.clone()
        self.transition_base_height = self._get_base_heights().unsqueeze(-1).clone()
        self.transition_feet_contact = self.contact_forces[:, self.feet_indices, 2].clone()
        self.transition_actions = self.actions.clone()
        self.transition_previous_actions = self.last_actions.clone()
        self.transition_dof_vel = self.dof_vel.clone()
        self.transition_previous_dof_vel = self.last_dof_vel.clone()
        self.transition_torques = self.torques.clone()
        self.transition_previous_torques = self.last_torques.clone()
        self.transition_episode_length = self.episode_length_buf.unsqueeze(-1).to(dtype=torch.float32).clone()

    def compute_observations(self):
        policy_proprio = torch.cat(
            (
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                self.reindex((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos),
                self.reindex(self.dof_vel * self.obs_scales.dof_vel),
                self.action_history_buf[:, -1],
            ),
            dim=-1,
        )

        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec = torch.cat(
            (
                torch.ones(3, device=self.device) * noise_scales.ang_vel * noise_level,
                torch.ones(3, device=self.device) * noise_scales.gravity * noise_level,
                torch.zeros(3, device=self.device),
                torch.ones(12, device=self.device) * noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos,
                torch.ones(12, device=self.device) * noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel,
                torch.zeros(self.num_actions, device=self.device),
            ),
            dim=0,
        )
        if self.cfg.noise.add_noise:
            policy_proprio = policy_proprio + (2 * torch.rand_like(policy_proprio) - 1) * noise_vec

        clip_obs = self.cfg.normalization.clip_observations
        policy_proprio = torch.clip(policy_proprio, -clip_obs, clip_obs)
        self.obs_buf = torch.cat([policy_proprio, self.current_command_onehots], dim=-1)

        critic_proprio = torch.cat(
            (
                self.base_lin_vel,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                self.reindex((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos),
                self.reindex(self.dof_vel * self.obs_scales.dof_vel),
                self.action_history_buf[:, -1],
            ),
            dim=-1,
        )
        critic_privileged_extras = self._build_critic_privileged_extras()
        if critic_privileged_extras is not None:
            critic_proprio = torch.cat([critic_proprio, critic_privileged_extras], dim=-1)
        critic_proprio = torch.clip(critic_proprio, -clip_obs, clip_obs)
        self.privileged_obs_buf = torch.cat([critic_proprio, self.current_command_onehots], dim=-1)
        self.imitation_obs_buf = self._build_imitation_obs()

    def step(self, actions):
        self.action_history_buf = torch.cat(
            [
                self.action_history_buf[:, 1:].clone(),
                actions[:, None, :].clone(),
            ],
            dim=1,
        )
        actions = self.reindex(actions)
        actions = actions.to(self.device)
        self.global_counter += 1
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(
                self.sim,
                gymtorch.unwrap_tensor(self.torques),
            )
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        self.extras["transition_imitation_obs"] = self.transition_imitation_obs.clone()
        self.extras["transition_command_onehot"] = self.transition_command_onehot.clone()
        self.extras["transition_skill_ids"] = self.transition_skill_ids.clone()
        self.extras["transition_commands"] = self.transition_commands.clone()
        self.extras["transition_base_lin_vel"] = self.transition_base_lin_vel.clone()
        self.extras["transition_base_ang_vel"] = self.transition_base_ang_vel.clone()
        self.extras["transition_projected_gravity"] = self.transition_projected_gravity.clone()
        self.extras["transition_base_height"] = self.transition_base_height.clone()
        self.extras["transition_feet_contact"] = self.transition_feet_contact.clone()
        self.extras["transition_actions"] = self.transition_actions.clone()
        self.extras["transition_previous_actions"] = self.transition_previous_actions.clone()
        self.extras["transition_dof_vel"] = self.transition_dof_vel.clone()
        self.extras["transition_previous_dof_vel"] = self.transition_previous_dof_vel.clone()
        self.extras["transition_torques"] = self.transition_torques.clone()
        self.extras["transition_previous_torques"] = self.transition_previous_torques.clone()
        self.extras["transition_episode_length"] = self.transition_episode_length.clone()
        self.extras["skill_ids"] = self.current_skill_ids.clone()
        if self.cfg.depth.use_camera and self.global_counter % self.cfg.depth.update_interval == 0:
            self.extras["depth"] = self.depth_buffer[:, -2]
        else:
            self.extras["depth"] = None
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]

        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        self.contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact

        self._post_physics_step_callback()
        self._capture_transition_state()
        self.check_termination()
        self.compute_reward()
        self.pasist_episode_task_returns += self.rew_buf

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.update_depth_buffer()
        self.compute_observations()

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_torques[:] = self.torques[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return

        completed_mask = self.episode_length_buf[env_ids] > 0
        if (
            self.skill_selector is not None
            and bool(self.pasist_cfg.use_skill_selector)
            and not bool(getattr(self.pasist_cfg, "use_gpu_task_reward", False))
            and torch.any(completed_mask)
        ):
            completed_env_ids = env_ids[completed_mask]
            self.skill_selector.update(
                self.current_skill_ids[completed_env_ids],
                self.pasist_episode_task_returns[completed_env_ids],
            )

        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length == 0):
            self._update_command_curriculum(env_ids)

        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)
        self._sample_pasist_skills(env_ids)

        self.last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.last_torques[env_ids] = 0.0
        self.last_root_vel[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        if self.obs_history_buf is not None:
            self.obs_history_buf[env_ids, :, :] = 0.0
        self.action_history_buf[env_ids, :, :] = 0.0
        self.pasist_episode_task_returns[env_ids] = 0.0

        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            )
            self.episode_sums[key][env_ids] = 0.0
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        self.lag_buffer[env_ids, :, :] = 0
        self.phase[env_ids, :] = 0
        self.phase_time[env_ids, :] = 0
