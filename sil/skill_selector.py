from __future__ import annotations

import torch


class SkillSelector:
    def __init__(
        self,
        num_skills: int,
        optimal_task_rewards: tuple[float, ...] | list[float] | None = None,
        temperature: float = 1.0,
        epsilon: float = 1.0e-6,
        device: str = "cuda:0",
    ) -> None:
        if num_skills <= 0:
            raise ValueError("num_skills must be positive")
        self.device = torch.device(device)
        self.num_skills = int(num_skills)
        self.temperature = float(max(temperature, epsilon))
        self.epsilon = float(epsilon)
        if optimal_task_rewards is None:
            optimal = torch.ones(self.num_skills, dtype=torch.float32, device=self.device)
        else:
            optimal = torch.as_tensor(
                optimal_task_rewards,
                dtype=torch.float32,
                device=self.device,
            ).reshape(-1)
            if int(optimal.shape[0]) != self.num_skills:
                raise ValueError("optimal_task_rewards length must match num_skills")
            optimal = torch.clamp(optimal, min=self.epsilon)
        self.optimal_task_rewards = optimal
        self.reward_sums = torch.zeros(self.num_skills, dtype=torch.float32, device=self.device)
        self.counts = torch.zeros(self.num_skills, dtype=torch.float32, device=self.device)

    def update(self, skill_ids: torch.Tensor, task_rewards: torch.Tensor) -> None:
        flat_skill_ids = skill_ids.reshape(-1).to(device=self.device, dtype=torch.long)
        flat_task_rewards = task_rewards.reshape(-1).to(device=self.device, dtype=torch.float32)
        if flat_skill_ids.numel() == 0:
            return
        ones = torch.ones_like(flat_task_rewards)
        self.reward_sums.scatter_add_(0, flat_skill_ids, flat_task_rewards)
        self.counts.scatter_add_(0, flat_skill_ids, ones)

    def average_task_rewards(self) -> torch.Tensor:
        valid = self.counts > 0
        zeros = torch.zeros_like(self.reward_sums)
        averages = torch.where(valid, self.reward_sums / torch.clamp(self.counts, min=1.0), zeros)
        return averages

    def mastery_ratios(self) -> torch.Tensor:
        return self.average_task_rewards() / self.optimal_task_rewards

    def sampling_probabilities(self) -> torch.Tensor:
        mastery = self.mastery_ratios()
        deficits = 1.0 / (mastery + self.epsilon)
        logits = deficits / self.temperature
        return logits / torch.clamp(logits.sum(), min=self.epsilon)

    def sample_skill_ids(self, num_samples: int) -> torch.Tensor:
        probabilities = self.sampling_probabilities()
        return torch.multinomial(probabilities, num_samples=int(num_samples), replacement=True)

    def summary(self) -> dict[str, list[float]]:
        return {
            "average_task_rewards": self.average_task_rewards().detach().cpu().tolist(),
            "mastery_ratios": self.mastery_ratios().detach().cpu().tolist(),
            "sampling_probabilities": self.sampling_probabilities().detach().cpu().tolist(),
        }
