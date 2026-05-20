from __future__ import annotations


def _to_dict(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    return value


def apply_batch_profile(env_cfg, train_cfg):
    runtime_cfg = getattr(train_cfg, "runtime", None)
    if runtime_cfg is None:
        return {
            "profile": "implicit",
            "num_envs": int(env_cfg.env.num_envs),
            "num_steps_per_env": int(train_cfg.runner.num_steps_per_env),
            "num_mini_batches": int(train_cfg.algorithm.num_mini_batches),
        }

    profile_name = getattr(runtime_cfg, "batch_profile", "default")
    if profile_name in (None, "", "custom"):
        summary = {
            "profile": "custom",
            "num_envs": int(env_cfg.env.num_envs),
            "num_steps_per_env": int(train_cfg.runner.num_steps_per_env),
            "num_mini_batches": int(train_cfg.algorithm.num_mini_batches),
        }
        pasist_cfg = getattr(train_cfg, "pasist", None)
        if pasist_cfg is not None:
            if hasattr(pasist_cfg, "discriminator_batch_size"):
                summary["discriminator_batch_size"] = int(
                    pasist_cfg.discriminator_batch_size
                )
            if hasattr(pasist_cfg, "sil_buffer_capacity_per_skill"):
                summary["sil_buffer_capacity_per_skill"] = int(
                    pasist_cfg.sil_buffer_capacity_per_skill
                )
        return summary

    profiles = _to_dict(getattr(runtime_cfg, "batch_profiles", {}))
    if profile_name not in profiles:
        available = sorted(profiles.keys())
        raise ValueError(
            f"Unknown batch_profile '{profile_name}'. Available profiles: {available} or 'custom'."
        )

    profile = _to_dict(profiles[profile_name])
    if "num_envs" in profile:
        env_cfg.env.num_envs = int(profile["num_envs"])
    if "num_steps_per_env" in profile:
        train_cfg.runner.num_steps_per_env = int(profile["num_steps_per_env"])
    if "num_mini_batches" in profile:
        train_cfg.algorithm.num_mini_batches = int(profile["num_mini_batches"])
    if "num_learning_epochs" in profile:
        train_cfg.algorithm.num_learning_epochs = int(profile["num_learning_epochs"])

    pasist_cfg = getattr(train_cfg, "pasist", None)
    if pasist_cfg is not None:
        if "discriminator_batch_size" in profile and hasattr(
            pasist_cfg, "discriminator_batch_size"
        ):
            pasist_cfg.discriminator_batch_size = int(profile["discriminator_batch_size"])
        if "sil_buffer_capacity_per_skill" in profile and hasattr(
            pasist_cfg, "sil_buffer_capacity_per_skill"
        ):
            pasist_cfg.sil_buffer_capacity_per_skill = int(
                profile["sil_buffer_capacity_per_skill"]
            )

    summary = {
        "profile": str(profile_name),
        "num_envs": int(env_cfg.env.num_envs),
        "num_steps_per_env": int(train_cfg.runner.num_steps_per_env),
        "num_mini_batches": int(train_cfg.algorithm.num_mini_batches),
    }
    if pasist_cfg is not None:
        if hasattr(pasist_cfg, "discriminator_batch_size"):
            summary["discriminator_batch_size"] = int(
                pasist_cfg.discriminator_batch_size
            )
        if hasattr(pasist_cfg, "sil_buffer_capacity_per_skill"):
            summary["sil_buffer_capacity_per_skill"] = int(
                pasist_cfg.sil_buffer_capacity_per_skill
            )
    return summary
