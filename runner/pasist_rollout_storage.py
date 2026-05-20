from __future__ import annotations

import torch


class PasistRolloutStorage:
    class Transition:
        def __init__(self):
            self.observations = None
            self.critic_observations = None
            self.actions = None
            self.reward_total = None
            self.reward_task = None
            self.reward_reg = None
            self.reward_sil = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_std = None
            self.imitation_obs = None
            self.command_onehots = None
            self.skill_ids = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: list[int],
        privileged_obs_shape: list[int],
        action_shape: list[int],
        imitation_obs_shape: list[int],
        command_shape: list[int],
        device: str = "cpu",
    ):
        self.device = device
        self.num_envs = int(num_envs)
        self.num_transitions_per_env = int(num_transitions_per_env)
        self.observations = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *actor_obs_shape,
            device=device,
        )
        self.critic_observations = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *privileged_obs_shape,
            device=device,
        )
        self.actions = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *action_shape,
            device=device,
        )
        self.reward_total = torch.zeros(
            num_transitions_per_env,
            num_envs,
            1,
            device=device,
        )
        self.reward_task = torch.zeros_like(self.reward_total)
        self.reward_reg = torch.zeros_like(self.reward_total)
        self.reward_sil = torch.zeros_like(self.reward_total)
        self.dones = torch.zeros_like(self.reward_total)
        self.values = torch.zeros_like(self.reward_total)
        self.actions_log_prob = torch.zeros_like(self.reward_total)
        self.returns = torch.zeros_like(self.reward_total)
        self.advantages = torch.zeros_like(self.reward_total)
        self.mu = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *action_shape,
            device=device,
        )
        self.sigma = torch.zeros_like(self.mu)
        self.imitation_obs = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *imitation_obs_shape,
            device=device,
        )
        self.command_onehots = torch.zeros(
            num_transitions_per_env,
            num_envs,
            *command_shape,
            device=device,
        )
        self.skill_ids = torch.zeros(
            num_transitions_per_env,
            num_envs,
            1,
            device=device,
            dtype=torch.long,
        )
        self._step = 0

    def add_transitions(self, transition: Transition):
        if self._step >= self.num_transitions_per_env:
            raise RuntimeError("PasistRolloutStorage is full")
        self.observations[self._step].copy_(transition.observations)
        self.critic_observations[self._step].copy_(transition.critic_observations)
        self.actions[self._step].copy_(transition.actions)
        self.reward_total[self._step].copy_(transition.reward_total)
        self.reward_task[self._step].copy_(transition.reward_task)
        self.reward_reg[self._step].copy_(transition.reward_reg)
        self.reward_sil[self._step].copy_(transition.reward_sil)
        self.dones[self._step].copy_(transition.dones.bool().unsqueeze(-1))
        self.values[self._step].copy_(transition.values)
        self.actions_log_prob[self._step].copy_(transition.actions_log_prob)
        self.mu[self._step].copy_(transition.action_mean)
        self.sigma[self._step].copy_(transition.action_std)
        self.imitation_obs[self._step].copy_(transition.imitation_obs)
        self.command_onehots[self._step].copy_(transition.command_onehots)
        self.skill_ids[self._step].copy_(transition.skill_ids.to(dtype=torch.long).unsqueeze(-1))
        self._step += 1

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float):
        advantage = torch.zeros(self.num_envs, 1, device=self.device)
        for step in reversed(range(self._step)):
            if step == self._step - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = (
                self.reward_total[step]
                + next_is_not_terminal * gamma * next_values
                - self.values[step]
            )
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]
        advantages = self.returns[: self._step] - self.values[: self._step]
        self.advantages[: self._step] = (
            (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        )

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int):
        batch_size = self.num_envs * self._step
        num_mini_batches = max(int(num_mini_batches), 1)
        mini_batch_size = max(batch_size // num_mini_batches, 1)

        obs = self.observations[: self._step].flatten(0, 1)
        critic_obs = self.critic_observations[: self._step].flatten(0, 1)
        actions = self.actions[: self._step].flatten(0, 1)
        values = self.values[: self._step].flatten(0, 1)
        returns = self.returns[: self._step].flatten(0, 1)
        advantages = self.advantages[: self._step].flatten(0, 1)
        old_log_prob = self.actions_log_prob[: self._step].flatten(0, 1)
        old_mu = self.mu[: self._step].flatten(0, 1)
        old_sigma = self.sigma[: self._step].flatten(0, 1)

        for _ in range(num_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = min((i + 1) * mini_batch_size, batch_size)
                batch_indices = indices[start:end]
                yield (
                    obs[batch_indices],
                    critic_obs[batch_indices],
                    actions[batch_indices],
                    values[batch_indices],
                    advantages[batch_indices],
                    returns[batch_indices],
                    old_log_prob[batch_indices],
                    old_mu[batch_indices],
                    old_sigma[batch_indices],
                )

    def extract_episodes_tensor(self) -> list[dict[str, torch.Tensor]]:
        if self._step == 0:
            return []
        field_tensors = {
            "obs": self.observations[: self._step],
            "critic_obs": self.critic_observations[: self._step],
            "actions": self.actions[: self._step],
            "reward_total": self.reward_total[: self._step],
            "reward_task": self.reward_task[: self._step],
            "reward_reg": self.reward_reg[: self._step],
            "reward_sil": self.reward_sil[: self._step],
            "dones": self.dones[: self._step],
            "skill_ids": self.skill_ids[: self._step],
            "imitation_obs": self.imitation_obs[: self._step],
            "command_onehots": self.command_onehots[: self._step],
        }
        episodes = []
        for env_id in range(self.num_envs):
            done_mask = field_tensors["dones"][:, env_id, 0] > 0.5
            done_indices = torch.nonzero(done_mask, as_tuple=False).reshape(-1).tolist()
            start = 0
            for done_index in done_indices:
                end = int(done_index) + 1
                episodes.append(
                    {
                        key: tensor[start:end, env_id].clone()
                        for key, tensor in field_tensors.items()
                    }
                )
                start = end
            if start < self._step:
                tail_episode = {
                    key: tensor[start : self._step, env_id].clone()
                    for key, tensor in field_tensors.items()
                }
                if tail_episode["obs"].shape[0] > 0:
                    episodes.append(tail_episode)
        return episodes

    def clear(self):
        self._step = 0
