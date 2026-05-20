from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from modules.actor_critic_mlp import MLP
from rewards import compute_sil_reward


class SILDiscriminator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: int | Sequence[int] | None = (512, 256),
        activation: str = "elu",
        gradient_penalty_weight: float = 1.0,
        expert_target: float = 1.0,
        policy_target: float = -1.0,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = []
        if isinstance(hidden_dims, int):
            hidden_dims = [hidden_dims]
        self.input_dim = int(input_dim)
        self.gradient_penalty_weight = float(gradient_penalty_weight)
        self.expert_target = float(expert_target)
        self.policy_target = float(policy_target)
        self.backbone = MLP(
            input_dim=self.input_dim,
            hidden_dims=list(hidden_dims),
            output_dim=1,
            activation=activation,
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.backbone(observations).squeeze(-1)

    def sil_reward(
        self,
        policy_samples: torch.Tensor,
        positive_margin: float = 0.0,
    ) -> torch.Tensor:
        scores = self.forward(policy_samples)
        return compute_sil_reward(scores, positive_margin=positive_margin)

    def gradient_penalty(self, expert_samples: torch.Tensor) -> torch.Tensor:
        expert_samples = expert_samples.detach().requires_grad_(True)
        scores = self.forward(expert_samples)
        gradients = torch.autograd.grad(
            outputs=scores.sum(),
            inputs=expert_samples,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.reshape(gradients.shape[0], -1)
        return gradients.pow(2).sum(dim=1).mean()

    def compute_loss(
        self,
        expert_samples: torch.Tensor,
        policy_samples: torch.Tensor,
        gradient_penalty_weight: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        gp_weight = (
            self.gradient_penalty_weight
            if gradient_penalty_weight is None
            else float(gradient_penalty_weight)
        )
        expert_scores = self.forward(expert_samples)
        policy_scores = self.forward(policy_samples)
        expert_loss = torch.mean((expert_scores - self.expert_target) ** 2)
        policy_loss = torch.mean((policy_scores - self.policy_target) ** 2)
        gradient_penalty = self.gradient_penalty(expert_samples)
        total_loss = expert_loss + policy_loss + gp_weight * gradient_penalty
        return total_loss, {
            "expert_score": float(expert_scores.mean().item()),
            "policy_score": float(policy_scores.mean().item()),
            "expert_loss": float(expert_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "gradient_penalty": float(gradient_penalty.item()),
            "total_loss": float(total_loss.item()),
        }
