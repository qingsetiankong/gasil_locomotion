from .legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class Go2PureCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        n_proprio = 45 + 3
        history_len = 10
        history_encoding = False
        num_observations = n_proprio
        num_privileged_obs = None

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.42]
        default_joint_angles = {
            "FL_hip_joint": 0.1,
            "RL_hip_joint": 0.1,
            "FR_hip_joint": -0.1,
            "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0,
            "FR_thigh_joint": 0.8,
            "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5,
            "RL_calf_joint": -1.5,
            "FR_calf_joint": -1.5,
            "RR_calf_joint": -1.5,
        }
        start_joint_angles = {
            "FL_hip_joint": 0.0,
            "RL_hip_joint": 0.0,
            "FR_hip_joint": 0.0,
            "RR_hip_joint": 0.0,
            "FL_thigh_joint": 0.9,
            "RL_thigh_joint": 0.9,
            "FR_thigh_joint": 0.9,
            "RR_thigh_joint": 0.9,
            "FL_calf_joint": -1.8,
            "RL_calf_joint": -1.8,
            "FR_calf_joint": -1.8,
            "RR_calf_joint": -1.8,
        }

    class commands(LeggedRobotCfg.commands):
        curriculum = True
        max_forward_curriculum = 1.5
        max_backward_curriculum = 1.0
        max_lat_curriculum = 1.0
        num_commands = 4
        resampling_time = 10.0
        heading_command = True
        global_reference = False

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-0.5, 0.5]
            lin_vel_y = [-0.5, 0.5]
            ang_vel_yaw = [-1.0, 1.0]
            heading = [-3.14, 3.14]

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {"joint": 40.0}
        damping = {"joint": 1.0}
        action_scale = 0.25
        decimation = 4
        hip_scale_reduction = 0.5
        use_filter = True

    class asset(LeggedRobotCfg.asset):
        file = "{ROOT_DIR}/resources/go2/urdf/go2.urdf"
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 0
        flip_visual_attachments = True

    class rewards(LeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.32
        clearance_height_target = -0.22
        only_positive_rewards = True

        class scales(LeggedRobotCfg.rewards.scales):
            torques = 0.0
            powers = -2e-5
            termination = 0.0
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            dof_vel = 0.0
            dof_acc = -2.5e-7
            base_height = -10.0
            feet_air_time = 0.0
            collision = 0.0
            stumble = 0.0
            action_rate = -0.01
            action_smoothness = -0.01
            stand_still = 0.0
            foot_clearance = -0.5
            orientation = -0.2

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.2, 1.25]
        randomize_restitution = False
        restitution_range = [0.0, 1.0]
        randomize_base_mass = True
        added_mass_range = [-1.0, 2.0]
        randomize_base_com = True
        added_com_range = [-0.05, 0.05]
        push_robots = True
        push_interval_s = 15.0
        max_push_vel_xy = 1.0
        randomize_motor = True
        motor_strength_range = [0.9, 1.1]
        randomize_kpkd = True
        kp_range = [0.9, 1.1]
        kd_range = [0.9, 1.1]
        randomize_lag_timesteps = False
        lag_timesteps = 3
        disturbance = False
        disturbance_range = [-30.0, 30.0]
        disturbance_interval = 8

    class depth(LeggedRobotCfg.depth):
        use_camera = False

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "trimesh"
        measure_heights = True
        include_act_obs_pair_buf = False


class Go2PureCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        learning_rate = 1e-3
        max_grad_norm = 1.0
        num_learning_epochs = 5
        num_mini_batches = 4

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = "elu"

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "ActorCriticMLP"
        algorithm_class_name = "PPO"
        num_steps_per_env = 24
        max_iterations = 5000
        save_interval = 100
        experiment_name = "go2_pure_slr"
        run_name = "rough"

    class runtime:
        # "default": full-size profile for larger GPUs
        # "small_vram": smaller rollout/update batches for limited VRAM
        # "tiny_vram": even smaller profile for laptop-class GPUs
        # "custom": do not apply a preset; use the numbers you edit manually
        batch_profile = "default"
        batch_profiles = {
            "default": {
                "num_envs": 4096,
                "num_steps_per_env": 24,
                "num_mini_batches": 4,
            },
            "small_vram": {
                "num_envs": 1024,
                "num_steps_per_env": 24,
                "num_mini_batches": 8,
            },
            "tiny_vram": {
                "num_envs": 512,
                "num_steps_per_env": 16,
                "num_mini_batches": 8,
            },
        }
