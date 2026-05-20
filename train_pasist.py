import os
from datetime import datetime

from numpy_compat import ensure_numpy_legacy_aliases

ensure_numpy_legacy_aliases()
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")

import isaacgym  # noqa: F401

from configs import Go2PasistCfg, Go2PasistCfgPPO
from envs.pasist_legged_robot import PasistLeggedRobot
from global_config import ROOT_DIR
from runner.pasist_on_policy_runner import PasistOnPolicyRunner
from utils import (
    apply_batch_profile,
    class_to_dict,
    get_args,
    parse_sim_params,
    set_seed,
    update_cfg_from_args,
)


def train(args):
    env_cfg = Go2PasistCfg()
    train_cfg = Go2PasistCfgPPO()

    if args.flat_terrain:
        env_cfg.terrain.mesh_type = "plane"
        env_cfg.terrain.curriculum = False
        env_cfg.terrain.measure_heights = False
        train_cfg.runner.run_name = "flat"

    batch_summary = apply_batch_profile(env_cfg, train_cfg)
    env_cfg, train_cfg = update_cfg_from_args(env_cfg, train_cfg, args)
    env_cfg.seed = train_cfg.seed
    set_seed(env_cfg.seed)
    print(
        "[INFO] Batch profile: "
        f"{batch_summary['profile']} "
        f"(num_envs={env_cfg.env.num_envs}, "
        f"num_steps_per_env={train_cfg.runner.num_steps_per_env}, "
        f"num_mini_batches={train_cfg.algorithm.num_mini_batches}, "
        f"discriminator_batch_size={train_cfg.pasist.discriminator_batch_size}, "
        f"sil_buffer_capacity_per_skill={train_cfg.pasist.sil_buffer_capacity_per_skill})"
    )

    sim_params = parse_sim_params(args, {"sim": class_to_dict(env_cfg.sim)})
    env = PasistLeggedRobot(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=args.headless,
    )
    print(
        "[INFO] PASIST obs dims: "
        f"actor={env.num_obs}, critic={env.num_privileged_obs}, "
        f"action={env.num_actions}, imitation={env.imitation_obs_dim}"
    )

    log_root = os.path.join(ROOT_DIR, "logs", train_cfg.runner.experiment_name)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(log_root, f"{timestamp}_{train_cfg.runner.run_name}")
    os.makedirs(log_dir, exist_ok=True)

    runner = PasistOnPolicyRunner(
        env=env,
        train_cfg=class_to_dict(train_cfg),
        log_dir=log_dir,
        device=args.rl_device,
    )
    runner.learn(
        num_learning_iterations=train_cfg.runner.max_iterations,
        init_at_random_ep_len=True,
    )


if __name__ == "__main__":
    train(get_args())
