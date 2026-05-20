from __future__ import annotations

from .go2_pure_config import Go2PureCfg, Go2PureCfgPPO
from .skill_config import ALL_SKILL_BUNDLE, DEFAULT_SKILL_BUNDLE


ACTIVE_SKILL_BUNDLE = DEFAULT_SKILL_BUNDLE
DEFAULT_CRITIC_PRIVILEGED_FEATURES = {
    "base_height": True,
    "feet_contact": True,
    "feet_height": True,
    "torques": True,
}


class Go2PasistCfg(Go2PureCfg):
    class env(Go2PureCfg.env):
        history_encoding = False
        history_len = 0
        num_observations = 49
        num_privileged_obs = 73

    class pasist:
        available_skill_configs = ALL_SKILL_BUNDLE["skill_configs"]
        skill_configs = ACTIVE_SKILL_BUNDLE["skill_configs"]
        skill_names = ACTIVE_SKILL_BUNDLE["skill_names"]
        skill_onehot_map = ACTIVE_SKILL_BUNDLE["skill_onehot_map"]
        target_pose_paths = ACTIVE_SKILL_BUNDLE["target_pose_paths"]
        skill_task_weights = ACTIVE_SKILL_BUNDLE["skill_task_weights"]
        skill_base_height_targets = ACTIVE_SKILL_BUNDLE["skill_base_height_targets"]
        skill_support_feet = ACTIVE_SKILL_BUNDLE["skill_support_feet"]
        use_gpu_task_reward = True
        velocity_range = (-0.5, 0.5)
        use_skill_selector = True
        selector_temperature = 1.0
        selector_epsilon = 1.0e-6
        optimal_task_rewards = ACTIVE_SKILL_BUNDLE["optimal_task_rewards"]
        critic_privileged_features = DEFAULT_CRITIC_PRIVILEGED_FEATURES
        critic_contact_force_threshold = 1.0


class Go2PasistCfgPPO(Go2PureCfgPPO):
    class runner(Go2PureCfgPPO.runner):
        algorithm_class_name = "PasistPPO"
        runner_class_name = "PasistOnPolicyRunner"
        experiment_name = "go2_pasist_gpu"
        run_name = "multi_skill"

    class pasist:
        available_skill_configs = ALL_SKILL_BUNDLE["skill_configs"]
        skill_configs = ACTIVE_SKILL_BUNDLE["skill_configs"]
        skill_task_weights = ACTIVE_SKILL_BUNDLE["skill_task_weights"]
        skill_base_height_targets = ACTIVE_SKILL_BUNDLE["skill_base_height_targets"]
        skill_support_feet = ACTIVE_SKILL_BUNDLE["skill_support_feet"]
        use_gpu_task_reward = True
        use_skill_selector = True
        selector_temperature = 1.0
        selector_epsilon = 1.0e-6
        optimal_task_rewards = ACTIVE_SKILL_BUNDLE["optimal_task_rewards"]
        critic_privileged_features = DEFAULT_CRITIC_PRIVILEGED_FEATURES
        critic_contact_force_threshold = 1.0
        enable_sil = True
        discriminator_hidden_dims = (512, 256)
        discriminator_activation = "elu"
        discriminator_learning_rate = 5.0e-4
        discriminator_weight_decay = 0.0
        discriminator_gradient_penalty_weight = 1.0
        discriminator_expert_target = 1.0
        discriminator_policy_target = -1.0
        discriminator_batch_size = 512
        discriminator_updates_per_iteration = 1
        discriminator_max_updates_per_iteration = 4
        discriminator_min_updates_per_iteration = 1
        discriminator_adaptive_updates = True
        sil_buffer_capacity_per_skill = 128
        min_sil_buffer_trajectories_for_discriminator = 20
        trajectory_dtw_weight = 1.0
        trajectory_reference_length_ratio = 0.5
        trajectory_normalize_dtw = True
        trajectory_task_reward_normalization_length = 24.0
        trajectory_dtw_feature_slices = ((0, 12),)
        trajectory_imitation_joint_space = "relative"
        trajectory_target_joint_space = "absolute"
        trajectory_min_task_return = 0.0
        trajectory_max_dtw_distance = 100.0
        sil_update_interval = 1
        sil_use_completed_episodes_only = True
        sigma_t = 0.5
        sigma_sil = 0.6
        sil_reward_positive_margin = 0.1
        sil_weight_dtw_decay_rate = 10.0
        sil_weight_confidence_min_margin = 0.2
        sil_weight_confidence_max_margin = 0.6
        sil_weight_warmup_trajectories = 0
        sil_weight_cap = 0.4
        omega_r = 1.0
        bootstrap_target_pose_trajectories = True
        bootstrap_trajectory_length = 24
        bootstrap_assessment_score = -1.0e6
        regularization_weights = {
            # KiRAS-style control regularizers kept separate from the
            # skill-specific task reward so later multi-critic work can
            # cleanly split r_T and r_R.
            "action_rate_penalty_weight": 0.2,
            "torque_penalty_weight": 2.5e-5,
            "delta_torque_penalty_weight": 1.0e-3,
            "joint_acceleration_penalty_weight": 1.25e-8,
            "angular_velocity_x_penalty_weight": 1.0e-3,
            "angular_velocity_z_penalty_weight": 1.0e-3,
            "linear_velocity_y_penalty_weight": 1.0e-3,
        }

    class runtime(Go2PureCfgPPO.runtime):
        batch_profile = "default"
        batch_profiles = {
            "default": {
                "num_envs": 4096,
                "num_steps_per_env": 24,
                "num_mini_batches": 4,
                "discriminator_batch_size": 512,
                "sil_buffer_capacity_per_skill": 128,
            },
            "small_vram": {
                "num_envs": 1024,
                "num_steps_per_env": 24,
                "num_mini_batches": 8,
                "discriminator_batch_size": 128,
                "sil_buffer_capacity_per_skill": 64,
            },
            "tiny_vram": {
                "num_envs": 512,
                "num_steps_per_env": 16,
                "num_mini_batches": 8,
                "discriminator_batch_size": 64,
                "sil_buffer_capacity_per_skill": 32,
            },
        }
