from __future__ import annotations

import os
import statistics
import time
from collections import deque

import torch
import torch.optim as optim

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from algorithm.pasist_ppo import PasistPPO
from envs.pasist_legged_robot import PasistLeggedRobot
from modules import ActorCriticMLP
from rewards import (
    compute_multi_skill_task_reward_torch,
    compute_regularization_reward_torch,
    compute_reward_terms_torch,
    compute_sil_confidence_weight,
    compute_sil_weight,
    compute_sil_warmup_weight,
)
from sil import SILBuffer, SILDiscriminator, SkillSelector, TrajectorySelector


class PasistOnPolicyRunner:
    def __init__(
        self,
        env: PasistLeggedRobot,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cuda:0",
    ):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.pasist_cfg = train_cfg["pasist"]
        self.device = device
        self.env = env
        self._default_dof_pos_vector = self.env.default_dof_pos[0].detach().to(self.device)
        self._use_gpu_task_reward = bool(self.pasist_cfg.get("use_gpu_task_reward", False))
        self._selector_episode_task_returns = torch.zeros(
            self.env.num_envs,
            dtype=torch.float32,
            device=self.device,
        )

        actor_critic = ActorCriticMLP(
            num_actor_obs=env.num_obs,
            num_critic_obs=env.num_privileged_obs or env.num_obs,
            num_actions=env.num_actions,
            **self.policy_cfg,
        )
        actor_critic.to(self.device)

        self.alg = PasistPPO(
            actor_critic=actor_critic,
            device=self.device,
            **self.alg_cfg,
        )
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.alg.init_storage(
            num_envs=self.env.num_envs,
            num_transitions_per_env=self.num_steps_per_env,
            actor_obs_shape=[env.num_obs],
            privileged_obs_shape=[env.num_privileged_obs or env.num_obs],
            action_shape=[env.num_actions],
            imitation_obs_shape=[env.imitation_obs_dim],
            command_shape=[env.command_dim],
        )

        self.skill_selector = None
        if bool(self.pasist_cfg["use_skill_selector"]):
            self.skill_selector = SkillSelector(
                num_skills=env.num_skills,
                optimal_task_rewards=self.pasist_cfg["optimal_task_rewards"],
                temperature=self.pasist_cfg["selector_temperature"],
                epsilon=self.pasist_cfg["selector_epsilon"],
                device=self.device,
            )
            self.env.set_skill_selector(self.skill_selector)

        imitation_joint_space = str(self.pasist_cfg.get("trajectory_imitation_joint_space", "relative"))
        target_joint_space = str(self.pasist_cfg.get("trajectory_target_joint_space", "absolute"))
        self.trajectory_selector = TrajectorySelector(
            num_skills=env.num_skills,
            device=self.device,
            dtw_weight=self.pasist_cfg["trajectory_dtw_weight"],
            reference_length_ratio=self.pasist_cfg["trajectory_reference_length_ratio"],
            normalize_dtw=self.pasist_cfg["trajectory_normalize_dtw"],
            dtw_feature_slices=self.pasist_cfg["trajectory_dtw_feature_slices"],
            task_reward_normalization_length=self.pasist_cfg["trajectory_task_reward_normalization_length"],
            min_task_return=self.pasist_cfg["trajectory_min_task_return"],
            max_dtw_distance=self.pasist_cfg["trajectory_max_dtw_distance"],
            imitation_joint_pos_slice=(1, 13),
            imitation_joint_pos_offset=self._resolve_dtw_joint_pos_offset(imitation_joint_space),
            target_joint_pos_slice=(0, 12),
            target_joint_pos_offset=self._resolve_dtw_joint_pos_offset(target_joint_space),
        )
        self.sil_buffer = SILBuffer(
            capacity_per_skill=self.pasist_cfg["sil_buffer_capacity_per_skill"],
            device=self.device,
        )
        self._bootstrap_sil_buffer_from_target_poses()

        self.discriminator = None
        self.discriminator_optimizer = None
        if bool(self.pasist_cfg["enable_sil"]):
            disc_input_dim = self._infer_discriminator_input_dim()
            self.discriminator = SILDiscriminator(
                input_dim=disc_input_dim,
                hidden_dims=self.pasist_cfg["discriminator_hidden_dims"],
                activation=self.pasist_cfg["discriminator_activation"],
                gradient_penalty_weight=self.pasist_cfg["discriminator_gradient_penalty_weight"],
                expert_target=self.pasist_cfg["discriminator_expert_target"],
                policy_target=self.pasist_cfg["discriminator_policy_target"],
            ).to(self.device)
            self.discriminator_optimizer = optim.Adam(
                self.discriminator.parameters(),
                lr=self.pasist_cfg["discriminator_learning_rate"],
                weight_decay=self.pasist_cfg["discriminator_weight_decay"],
            )

        self._last_disc_separation = 0.0
        self._last_disc_expert_score = 0.0
        self._last_disc_policy_score = 0.0

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.env.reset()

    def _resolve_dtw_joint_pos_offset(self, joint_space: str) -> torch.Tensor | None:
        if joint_space == "absolute":
            return None
        if joint_space == "relative":
            return self._default_dof_pos_vector
        raise ValueError(f"Unsupported DTW joint space: {joint_space}")

    def _infer_discriminator_input_dim(self) -> int:
        return (1 + 12 + self.env.command_dim) * 2

    def _compose_discriminator_frame_inputs(
        self,
        imitation_obs: torch.Tensor,
        command_onehot: torch.Tensor,
    ) -> torch.Tensor:
        base_height = imitation_obs[:, 0:1]
        joint_pos_rel = imitation_obs[:, 1:13] / 0.25
        return torch.cat([base_height, joint_pos_rel, command_onehot], dim=-1)

    def _compose_discriminator_transition_inputs(
        self,
        prev_imitation_obs: torch.Tensor,
        curr_imitation_obs: torch.Tensor,
        prev_command_onehot: torch.Tensor,
        curr_command_onehot: torch.Tensor,
    ) -> torch.Tensor:
        previous_frame = self._compose_discriminator_frame_inputs(
            imitation_obs=prev_imitation_obs,
            command_onehot=prev_command_onehot,
        )
        current_frame = self._compose_discriminator_frame_inputs(
            imitation_obs=curr_imitation_obs,
            command_onehot=curr_command_onehot,
        )
        return torch.cat([previous_frame, current_frame], dim=-1)

    def _bootstrap_sil_buffer_from_target_poses(self) -> None:
        if not bool(self.pasist_cfg.get("bootstrap_target_pose_trajectories", False)):
            return

        trajectory_length = max(
            int(self.pasist_cfg.get("bootstrap_trajectory_length", self.num_steps_per_env)),
            2,
        )
        assessment_score = float(
            self.pasist_cfg.get("bootstrap_assessment_score", -1.0e6)
        )
        target_joint_pose_bank = self.env.get_target_joint_pose_tensor().detach()
        skill_configs = self.pasist_cfg.get("skill_configs", ())

        for skill_idx in range(self.env.num_skills):
            target_joint_pose = target_joint_pose_bank[skill_idx].reshape(1, -1).repeat(trajectory_length, 1)
            joint_pos_rel = target_joint_pose - self._default_dof_pos_vector.reshape(1, -1)
            base_height = torch.full(
                (trajectory_length, 1),
                float(self.pasist_cfg["skill_base_height_targets"][skill_idx]),
                dtype=torch.float32,
                device=self.device,
            )
            skill_id = torch.full(
                (trajectory_length, 1),
                float(skill_idx),
                dtype=torch.float32,
                device=self.device,
            )
            imitation_obs = torch.cat([base_height, joint_pos_rel, skill_id], dim=-1)
            one_hot = torch.as_tensor(
                skill_configs[skill_idx]["one_hot"],
                dtype=torch.float32,
                device=self.device,
            ).reshape(1, -1).repeat(trajectory_length, 1)
            self.sil_buffer.add_episode_tensor(
                episode={
                    "imitation_obs": imitation_obs,
                    "command_onehots": one_hot,
                },
                assessment_score=assessment_score,
                skill_id=skill_idx,
                metadata={
                    "bootstrap_from_target_pose": True,
                    "dtw_distance": 0.0,
                    "task_return": 0.0,
                    "trajectory_length": trajectory_length,
                },
            )

    def _compute_task_reward_torch(
        self,
        env_task_rewards: torch.Tensor,
        infos: dict,
        skill_ids: torch.Tensor,
        imitation_obs: torch.Tensor,
    ) -> torch.Tensor:
        if not self._use_gpu_task_reward:
            return env_task_rewards

        transition_commands = infos["transition_commands"].to(self.device)
        transition_base_lin_vel = infos["transition_base_lin_vel"].to(self.device)
        transition_base_ang_vel = infos["transition_base_ang_vel"].to(self.device)
        transition_projected_gravity = infos["transition_projected_gravity"].to(self.device)
        transition_base_height = infos["transition_base_height"].to(self.device).reshape(-1)
        transition_feet_contact = infos["transition_feet_contact"].to(self.device)
        current_joint_abs = imitation_obs[:, 1:13] + self._default_dof_pos_vector
        target_joint_pose = self.env.get_target_joint_pose_tensor(skill_ids)

        task_reward = compute_multi_skill_task_reward_torch(
            skill_ids=skill_ids,
            skill_task_weights=self.pasist_cfg["skill_task_weights"],
            current_joint_position=current_joint_abs,
            target_joint_position=target_joint_pose,
            commanded_linear_velocity_xy=transition_commands[:, :2],
            measured_linear_velocity=transition_base_lin_vel,
            commanded_yaw_rate=transition_commands[:, 2],
            measured_angular_velocity=transition_base_ang_vel,
            projected_gravity=transition_projected_gravity,
            base_height=transition_base_height,
            skill_base_height_targets=self.pasist_cfg["skill_base_height_targets"],
            feet_contact=transition_feet_contact,
            skill_support_feet=self.pasist_cfg["skill_support_feet"],
        )
        return task_reward.unsqueeze(-1)

    def _update_skill_selector_with_task_rewards(
        self,
        task_rewards: torch.Tensor,
        skill_ids: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        if not self._use_gpu_task_reward or self.skill_selector is None:
            return
        flat_task_rewards = task_rewards.reshape(-1)
        self._selector_episode_task_returns += flat_task_rewards
        done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
        if done_ids.numel() == 0:
            return
        self.skill_selector.update(
            skill_ids[done_ids],
            self._selector_episode_task_returns[done_ids],
        )
        self._selector_episode_task_returns[done_ids] = 0.0

    def _compute_regularization_reward_torch(self, infos: dict) -> torch.Tensor:
        weights = self.pasist_cfg.get("regularization_weights", {})
        if not weights:
            return torch.zeros(self.env.num_envs, 1, dtype=torch.float32, device=self.device)

        transition_actions = infos["transition_actions"].to(self.device)
        transition_previous_actions = infos["transition_previous_actions"].to(self.device)
        transition_dof_vel = infos["transition_dof_vel"].to(self.device)
        transition_previous_dof_vel = infos["transition_previous_dof_vel"].to(self.device)
        transition_torques = infos["transition_torques"].to(self.device)
        transition_previous_torques = infos["transition_previous_torques"].to(self.device)
        transition_base_ang_vel = infos["transition_base_ang_vel"].to(self.device)
        transition_base_lin_vel = infos["transition_base_lin_vel"].to(self.device)
        transition_episode_length = infos["transition_episode_length"].to(self.device).reshape(-1)

        first_step_mask = (transition_episode_length <= 1.0).unsqueeze(-1)
        previous_actions = torch.where(
            first_step_mask,
            torch.zeros_like(transition_previous_actions),
            transition_previous_actions,
        )
        previous_dof_vel = torch.where(
            first_step_mask,
            torch.zeros_like(transition_previous_dof_vel),
            transition_previous_dof_vel,
        )
        previous_torques = torch.where(
            first_step_mask,
            torch.zeros_like(transition_previous_torques),
            transition_previous_torques,
        )

        regularization_reward = compute_regularization_reward_torch(
            action=transition_actions,
            previous_action=previous_actions,
            torques=transition_torques,
            previous_torques=previous_torques,
            dof_velocity=transition_dof_vel,
            previous_dof_velocity=previous_dof_vel,
            base_angular_velocity=transition_base_ang_vel,
            base_linear_velocity=transition_base_lin_vel,
            dt=self.env.dt,
            regularization_weights=weights,
        )
        return regularization_reward.unsqueeze(-1)

    def _get_discriminator_buffer_state(self) -> tuple[bool, int, int]:
        expert_trajectory_count = int(len(self.sil_buffer))
        expert_transition_pool = int(self.sil_buffer.num_transition_samples())
        warmup_threshold = int(max(self.pasist_cfg["min_sil_buffer_trajectories_for_discriminator"], 0))
        buffer_ready = (
            expert_trajectory_count >= warmup_threshold
            and expert_transition_pool > 0
        )
        return buffer_ready, expert_trajectory_count, expert_transition_pool

    def _compute_omega_sil_terms(self) -> dict[str, float]:
        if not bool(self.pasist_cfg["enable_sil"]):
            return {
                "omega_sil": 0.0,
                "omega_sil_dtw": 0.0,
                "omega_sil_confidence": 0.0,
                "omega_sil_warmup": 0.0,
                "discriminator_score_margin": 0.0,
            }
        buffer_ready, expert_trajectory_count, _ = self._get_discriminator_buffer_state()
        if not buffer_ready:
            return {
                "omega_sil": 0.0,
                "omega_sil_dtw": 0.0,
                "omega_sil_confidence": 0.0,
                "omega_sil_warmup": 0.0,
                "discriminator_score_margin": 0.0,
            }
        mean_dtw = self.sil_buffer.mean_dtw()
        omega_sil_dtw = compute_sil_weight(
            mean_dtw_distance=mean_dtw,
            sigma_sil=self.pasist_cfg["sigma_sil"],
            dtw_decay_rate=self.pasist_cfg["sil_weight_dtw_decay_rate"],
        )
        discriminator_score_margin = self._last_disc_expert_score - self._last_disc_policy_score
        omega_sil_confidence = compute_sil_confidence_weight(
            score_margin=torch.tensor(discriminator_score_margin, device=self.device),
            min_margin=self.pasist_cfg["sil_weight_confidence_min_margin"],
            max_margin=self.pasist_cfg["sil_weight_confidence_max_margin"],
        )
        omega_sil_warmup = compute_sil_warmup_weight(
            expert_trajectory_count=torch.tensor(float(expert_trajectory_count), device=self.device),
            warmup_start=self.pasist_cfg["min_sil_buffer_trajectories_for_discriminator"],
            warmup_trajectories=self.pasist_cfg["sil_weight_warmup_trajectories"],
        )
        omega_sil = float(
            torch.clamp(
                omega_sil_dtw * omega_sil_confidence * omega_sil_warmup,
                min=0.0,
                max=float(self.pasist_cfg["sil_weight_cap"]),
            ).item()
        )
        return {
            "omega_sil": omega_sil,
            "omega_sil_dtw": float(omega_sil_dtw.item()),
            "omega_sil_confidence": float(omega_sil_confidence.item()),
            "omega_sil_warmup": float(omega_sil_warmup.item()),
            "discriminator_score_margin": float(discriminator_score_margin),
        }

    def _compute_sil_reward_torch(
        self,
        previous_imitation_obs: torch.Tensor,
        current_imitation_obs: torch.Tensor,
        previous_command_onehot: torch.Tensor,
        current_command_onehot: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(self.pasist_cfg["enable_sil"]):
            return torch.zeros(self.env.num_envs, dtype=torch.float32, device=self.device)
        if self.discriminator is None or len(self.sil_buffer) == 0:
            return torch.zeros(self.env.num_envs, dtype=torch.float32, device=self.device)
        buffer_ready, _, _ = self._get_discriminator_buffer_state()
        if not buffer_ready:
            return torch.zeros(self.env.num_envs, dtype=torch.float32, device=self.device)
        discriminator_inputs = self._compose_discriminator_transition_inputs(
            prev_imitation_obs=previous_imitation_obs,
            curr_imitation_obs=current_imitation_obs,
            prev_command_onehot=previous_command_onehot,
            curr_command_onehot=current_command_onehot,
        )
        with torch.no_grad():
            sil_reward = self.discriminator.sil_reward(
                discriminator_inputs,
                positive_margin=self.pasist_cfg["sil_reward_positive_margin"],
            )
        return sil_reward.to(dtype=torch.float32, device=self.device)

    def _collect_policy_transition_inputs_from_rollout(self) -> torch.Tensor | None:
        episodes = self.alg.storage.extract_episodes_tensor()
        transition_inputs = []
        for episode in episodes:
            if int(episode["imitation_obs"].shape[0]) < 2:
                continue
            imitation_sequence = episode["imitation_obs"].to(device=self.device, dtype=torch.float32)
            command_sequence = episode["command_onehots"].to(device=self.device, dtype=torch.float32)
            transition_inputs.append(
                self._compose_discriminator_transition_inputs(
                    prev_imitation_obs=imitation_sequence[:-1],
                    curr_imitation_obs=imitation_sequence[1:],
                    prev_command_onehot=command_sequence[:-1],
                    curr_command_onehot=command_sequence[1:],
                )
            )
        if not transition_inputs:
            return None
        return torch.cat(transition_inputs, dim=0)

    def _compute_discriminator_update_count(self) -> int:
        separation = abs(self._last_disc_separation)
        max_updates = int(self.pasist_cfg["discriminator_max_updates_per_iteration"])
        min_updates = int(self.pasist_cfg["discriminator_min_updates_per_iteration"])
        if max_updates <= min_updates:
            return max(max_updates, 1)
        if separation <= 0.15:
            return max_updates
        if separation >= 0.60:
            return min_updates
        ratio = (separation - 0.15) / (0.60 - 0.15)
        return max(min_updates, int(round(max_updates - ratio * (max_updates - min_updates))))

    def update_discriminator(self) -> dict[str, float]:
        if not bool(self.pasist_cfg["enable_sil"]):
            return {}
        if self.discriminator is None or self.discriminator_optimizer is None:
            return {}
        buffer_ready, _, expert_transition_pool = self._get_discriminator_buffer_state()
        if not buffer_ready:
            return {
                "discriminator_buffer_ready": 0.0,
                "discriminator_expert_transition_pool": float(expert_transition_pool),
                "discriminator_effective_batch_size": 0.0,
            }
        policy_transition_inputs = self._collect_policy_transition_inputs_from_rollout()
        if policy_transition_inputs is None or policy_transition_inputs.numel() == 0:
            return {
                "discriminator_buffer_ready": 0.0,
                "discriminator_expert_transition_pool": float(expert_transition_pool),
                "discriminator_effective_batch_size": 0.0,
            }

        batch_size = min(
            int(self.pasist_cfg["discriminator_batch_size"]),
            int(policy_transition_inputs.shape[0]),
            int(expert_transition_pool),
        )
        if batch_size <= 0:
            return {
                "discriminator_buffer_ready": 0.0,
                "discriminator_expert_transition_pool": float(expert_transition_pool),
                "discriminator_effective_batch_size": 0.0,
            }

        adaptive = bool(self.pasist_cfg["discriminator_adaptive_updates"])
        target_updates = (
            self._compute_discriminator_update_count()
            if adaptive
            else int(self.pasist_cfg["discriminator_updates_per_iteration"])
        )

        expert_score_sum = 0.0
        policy_score_sum = 0.0
        gp_sum = 0.0
        loss_sum = 0.0
        num_updates = 0

        for _ in range(target_updates):
            expert_prev, expert_curr, expert_prev_command, expert_curr_command = (
                self.sil_buffer.sample_transition_conditioned_torch(batch_size=batch_size)
            )
            expert_tensor = self._compose_discriminator_transition_inputs(
                prev_imitation_obs=expert_prev,
                curr_imitation_obs=expert_curr,
                prev_command_onehot=expert_prev_command,
                curr_command_onehot=expert_curr_command,
            )
            sample_indices = torch.randint(
                low=0,
                high=policy_transition_inputs.shape[0],
                size=(batch_size,),
                device=self.device,
            )
            policy_tensor = policy_transition_inputs[sample_indices]
            loss, stats = self.discriminator.compute_loss(
                expert_samples=expert_tensor,
                policy_samples=policy_tensor,
            )
            self.discriminator_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(),
                self.alg.max_grad_norm,
            )
            self.discriminator_optimizer.step()

            expert_score_sum += stats["expert_score"]
            policy_score_sum += stats["policy_score"]
            gp_sum += stats["gradient_penalty"]
            loss_sum += stats["total_loss"]
            num_updates += 1

            if adaptive and num_updates >= 1:
                batch_separation = stats["expert_score"] - stats["policy_score"]
                if batch_separation > 0.40:
                    break

        if num_updates == 0:
            return {
                "discriminator_buffer_ready": 0.0,
                "discriminator_expert_transition_pool": float(expert_transition_pool),
                "discriminator_effective_batch_size": 0.0,
            }

        avg_expert = expert_score_sum / num_updates
        avg_policy = policy_score_sum / num_updates
        self._last_disc_expert_score = avg_expert
        self._last_disc_policy_score = avg_policy
        self._last_disc_separation = avg_expert - avg_policy
        return {
            "discriminator_buffer_ready": 1.0,
            "discriminator_expert_transition_pool": float(expert_transition_pool),
            "discriminator_effective_batch_size": float(batch_size),
            "discriminator_loss": loss_sum / num_updates,
            "discriminator_expert_score": avg_expert,
            "discriminator_policy_score": avg_policy,
            "discriminator_score_margin": self._last_disc_separation,
            "discriminator_gradient_penalty": gp_sum / num_updates,
        }

    def _select_sil_candidate_episodes(
        self,
        episodes: list[dict[str, torch.Tensor]],
    ) -> list[dict[str, torch.Tensor]]:
        if not episodes:
            return []
        if not bool(self.pasist_cfg["sil_use_completed_episodes_only"]):
            return episodes
        completed_episodes = []
        for episode in episodes:
            if float(episode["dones"].reshape(-1)[-1].item()) > 0.5:
                completed_episodes.append(episode)
        return completed_episodes if completed_episodes else episodes

    def update_sil_components(self, iteration_index: int | None = None) -> dict[str, float]:
        sil_update_interval = max(int(self.pasist_cfg["sil_update_interval"]), 1)
        stats = {
            "sil_update_interval": float(sil_update_interval),
            "sil_update_triggered": 0.0,
        }
        if iteration_index is not None and sil_update_interval > 1 and iteration_index % sil_update_interval != 0:
            stats.update(
                {
                    "trajectory_candidate_count": 0.0,
                    "trajectory_evaluated_count": 0.0,
                    "trajectory_accepted_count": 0.0,
                    "sil_buffer_num_trajectories": float(len(self.sil_buffer)),
                    "sil_buffer_mean_dtw": float(self.sil_buffer.mean_dtw().item())
                    if len(self.sil_buffer) > 0
                    else float("inf"),
                }
            )
            return stats

        episodes = self.alg.storage.extract_episodes_tensor()
        candidate_episodes = self._select_sil_candidate_episodes(episodes)
        accepted_count = 0
        evaluated_count = 0
        for episode in candidate_episodes:
            skill_id = int(episode["skill_ids"].reshape(-1)[0].item())
            target_pose = self.env.get_target_joint_pose_tensor(
                episode["skill_ids"].reshape(-1)[0:1]
            )[0]
            evaluation = self.trajectory_selector.evaluate_episode_tensor(
                episode=episode,
                target_pose=target_pose,
            )
            evaluated_count += 1
            if evaluation.accepted:
                accepted_count += 1
                self.sil_buffer.add_episode_tensor(
                    episode=episode,
                    assessment_score=evaluation.assessment_score,
                    skill_id=skill_id,
                    metadata={
                        "dtw_distance": evaluation.dtw_distance,
                        "task_return": evaluation.task_return,
                        "trajectory_length": evaluation.trajectory_length,
                    },
                )

        discriminator_stats = self.update_discriminator()
        stats.update(
            {
                "sil_update_triggered": 1.0,
                "trajectory_candidate_count": float(len(candidate_episodes)),
                "trajectory_evaluated_count": float(evaluated_count),
                "trajectory_accepted_count": float(accepted_count),
                "sil_buffer_num_trajectories": float(len(self.sil_buffer)),
                "sil_buffer_mean_dtw": float(self.sil_buffer.mean_dtw().item())
                if len(self.sil_buffer) > 0
                else float("inf"),
            }
        )
        stats.update(discriminator_stats)
        return stats

    def _aggregate_episode_metrics(self, ep_infos: list[dict]) -> dict[str, float]:
        if not ep_infos:
            return {}
        aggregated: dict[str, list[float]] = {}
        for ep_info in ep_infos:
            for key, value in ep_info.items():
                if isinstance(value, torch.Tensor):
                    tensor = value.detach()
                    if tensor.numel() == 0:
                        continue
                    aggregated.setdefault(key, []).append(float(tensor.float().mean().item()))
                else:
                    aggregated.setdefault(key, []).append(float(value))
        return {
            key: statistics.mean(values)
            for key, values in aggregated.items()
            if values
        }

    def _build_episode_log_lines(
        self,
        episode_metrics: dict[str, float],
        pad: int,
    ) -> list[str]:
        if not episode_metrics:
            return []
        preferred_keys = [
            "rew_tracking_lin_vel",
            "rew_tracking_ang_vel",
            "rew_orientation",
            "rew_action_rate",
            "rew_action_smoothness",
            "rew_base_height",
            "rew_foot_clearance",
            "rew_powers",
            "max_command_x",
            "terrain_level",
        ]
        labels = {
            "rew_tracking_lin_vel": "Episode tracking_lin_vel",
            "rew_tracking_ang_vel": "Episode tracking_ang_vel",
            "rew_orientation": "Episode orientation",
            "rew_action_rate": "Episode action_rate",
            "rew_action_smoothness": "Episode action_smoothness",
            "rew_base_height": "Episode base_height",
            "rew_foot_clearance": "Episode foot_clearance",
            "rew_powers": "Episode powers",
            "max_command_x": "Episode max_command_x",
            "terrain_level": "Episode terrain_level",
        }
        ordered_keys = [key for key in preferred_keys if key in episode_metrics]
        lines = []
        for key in ordered_keys:
            lines.append(f"{labels.get(key, key) + ':':>{pad}} {episode_metrics[key]:.4f}")
        return lines

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = True,
    ):
        if self.log_dir is not None and self.writer is None and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf,
                high=int(self.env.max_episode_length),
            )

        obs = self.env.get_observations().to(self.device)
        critic_obs = self.env.get_privileged_observations()
        if critic_obs is None:
            critic_obs = obs
        critic_obs = critic_obs.to(self.device)
        self.alg.actor_critic.train()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, 1, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, 1, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    previous_imitation_obs = self.env.get_imitation_obs().clone()
                    previous_command_onehot = self.env.get_command_onehot().clone()
                    actions = self.alg.act(obs, critic_obs)
                    obs, privileged_obs, task_rewards, dones, infos = self.env.step(actions)
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)

                    env_task_rewards = task_rewards.to(self.device).unsqueeze(-1)
                    dones = dones.to(self.device)
                    current_imitation_obs = infos["transition_imitation_obs"].to(self.device)
                    current_command_onehot = infos["transition_command_onehot"].to(self.device)
                    current_skill_ids = infos["transition_skill_ids"].to(self.device)
                    task_rewards = self._compute_task_reward_torch(
                        env_task_rewards=env_task_rewards,
                        infos=infos,
                        skill_ids=current_skill_ids,
                        imitation_obs=current_imitation_obs,
                    )
                    self._update_skill_selector_with_task_rewards(
                        task_rewards=task_rewards,
                        skill_ids=current_skill_ids,
                        dones=dones,
                    )

                    sil_reward = self._compute_sil_reward_torch(
                        previous_imitation_obs=previous_imitation_obs,
                        current_imitation_obs=current_imitation_obs,
                        previous_command_onehot=previous_command_onehot,
                        current_command_onehot=current_command_onehot,
                    )
                    regularization_reward = self._compute_regularization_reward_torch(infos=infos)
                    reward_terms = compute_reward_terms_torch(
                        task_reward=task_rewards,
                        sil_reward=sil_reward.unsqueeze(-1),
                        regularization_reward=regularization_reward,
                        sigma_t=self.pasist_cfg["sigma_t"],
                        omega_sil=self._compute_omega_sil_terms()["omega_sil"],
                        omega_r=self.pasist_cfg["omega_r"],
                    )
                    total_rewards = reward_terms["total_reward"].unsqueeze(-1)

                    self.alg.process_env_step(
                        rewards=total_rewards,
                        dones=dones,
                        infos=infos,
                        reward_task=task_rewards,
                        reward_reg=regularization_reward,
                        reward_sil=reward_terms["sil_reward"].unsqueeze(-1),
                        imitation_obs=current_imitation_obs,
                        command_onehots=current_command_onehot,
                        skill_ids=current_skill_ids,
                    )

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        cur_reward_sum += total_rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        if new_ids.numel() > 0:
                            rewbuffer.extend(
                                cur_reward_sum[new_ids].reshape(-1).cpu().numpy().tolist()
                            )
                            lenbuffer.extend(
                                cur_episode_length[new_ids].reshape(-1).cpu().numpy().tolist()
                            )
                            cur_reward_sum[new_ids] = 0
                            cur_episode_length[new_ids] = 0

            collection_time = time.time() - start
            learn_start = time.time()
            critic_obs = critic_obs.clone()
            self.alg.compute_returns(critic_obs)
            mean_value_loss, mean_surrogate_loss, mean_entropy = self.alg.update()
            sil_stats = self.update_sil_components(iteration_index=it)
            self.alg.clear_storage()
            learn_time = time.time() - learn_start

            if self.log_dir is not None:
                self._log(
                    it=it,
                    num_learning_iterations=num_learning_iterations,
                    collection_time=collection_time,
                    learn_time=learn_time,
                    mean_value_loss=mean_value_loss,
                    mean_surrogate_loss=mean_surrogate_loss,
                    mean_entropy=mean_entropy,
                    sil_stats=sil_stats,
                    ep_infos=ep_infos,
                    rewbuffer=rewbuffer,
                    lenbuffer=lenbuffer,
                )
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            ep_infos.clear()
            self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
            self.tot_time += collection_time + learn_time

        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _log(
        self,
        it: int,
        num_learning_iterations: int,
        collection_time: float,
        learn_time: float,
        mean_value_loss: float,
        mean_surrogate_loss: float,
        mean_entropy: float,
        sil_stats: dict[str, float],
        ep_infos: list,
        rewbuffer: deque,
        lenbuffer: deque,
    ):
        fps = int(self.num_steps_per_env * self.env.num_envs / (collection_time + learn_time))
        mean_std = self.alg.actor_critic.actor.get_std().mean().item()
        episode_metrics = self._aggregate_episode_metrics(ep_infos)
        if self.writer is not None:
            self.writer.add_scalar("Loss/value_function", mean_value_loss, it)
            self.writer.add_scalar("Loss/surrogate", mean_surrogate_loss, it)
            self.writer.add_scalar("Loss/entropy", mean_entropy, it)
            self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, it)
            self.writer.add_scalar("Policy/mean_noise_std", mean_std, it)
            self.writer.add_scalar("Perf/total_fps", fps, it)
            self.writer.add_scalar("Perf/collection_time", collection_time, it)
            self.writer.add_scalar("Perf/learning_time", learn_time, it)
            for key, value in sil_stats.items():
                self.writer.add_scalar(f"PASIST/{key}", value, it)
            selector_summary = self.env.get_skill_selector_summary()
            if selector_summary is not None:
                for index, prob in enumerate(selector_summary["sampling_probabilities"]):
                    self.writer.add_scalar(f"PASIST/skill_prob_{index}", prob, it)
            if len(rewbuffer) > 0:
                self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), it)
                self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), it)
            for key, value in episode_metrics.items():
                self.writer.add_scalar(f"Episode/{key}", value, it)

        mean_reward = statistics.mean(rewbuffer) if len(rewbuffer) > 0 else 0.0
        mean_ep_len = statistics.mean(lenbuffer) if len(lenbuffer) > 0 else 0.0
        episode_log_lines = self._build_episode_log_lines(episode_metrics=episode_metrics, pad=35)
        log_string = (
            f"{'#' * 80}\n"
            f" Learning iteration {it}/{self.current_learning_iteration + num_learning_iterations} \n"
            f"{'Computation:':>35} {fps:.0f} steps/s "
            f"(collection: {collection_time:.3f}s, learning: {learn_time:.3f}s)\n"
            f"{'Value function loss:':>35} {mean_value_loss:.4f}\n"
            f"{'Surrogate loss:':>35} {mean_surrogate_loss:.4f}\n"
            f"{'Entropy:':>35} {mean_entropy:.4f}\n"
            f"{'Learning rate:':>35} {self.alg.learning_rate:.6f}\n"
            f"{'Mean action noise std:':>35} {mean_std:.2f}\n"
            f"{'Mean reward:':>35} {mean_reward:.2f}\n"
            f"{'Mean episode length:':>35} {mean_ep_len:.2f}\n"
            f"{'SIL buffer trajectories:':>35} {sil_stats.get('sil_buffer_num_trajectories', 0.0):.0f}\n"
            f"{'SIL buffer mean DTW:':>35} {sil_stats.get('sil_buffer_mean_dtw', float('inf')):.4f}\n"
            f"{'Discriminator score margin:':>35} {sil_stats.get('discriminator_score_margin', 0.0):.4f}\n"
        )
        if episode_log_lines:
            log_string += "\n".join(episode_log_lines) + "\n"
        print(log_string, end="")

    def save(self, path: str):
        if self.log_dir is None:
            return
        payload = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iteration": self.current_learning_iteration,
        }
        if self.discriminator is not None:
            payload["discriminator_state_dict"] = self.discriminator.state_dict()
        if self.discriminator_optimizer is not None:
            payload["discriminator_optimizer_state_dict"] = self.discriminator_optimizer.state_dict()
        torch.save(payload, path)
