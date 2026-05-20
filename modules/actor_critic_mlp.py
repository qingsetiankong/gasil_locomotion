from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def _activation(name: str) -> nn.Module:
    mapping = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "selu": nn.SELU,
        "lrelu": nn.LeakyReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported activation: {name}")
    return mapping[key]()


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        output_dim: int,
        activation: str = "elu",
    ):
        super().__init__()
        hidden_dims = list(hidden_dims)
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(_activation(activation))
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        init_std: float,
        activation: str,
    ):
        super().__init__()
        self.mean_net = MLP(obs_dim, hidden_dims, action_dim, activation=activation)
        self.std_param = nn.Parameter(torch.full((action_dim,), float(init_std)))
        self._distribution: Normal | None = None
        self._action_mean: torch.Tensor | None = None

    def _current_std(self) -> torch.Tensor:
        return torch.clamp(self.std_param, min=1.0e-6)

    def _build_distribution(self, observations: torch.Tensor) -> Normal:
        mean = self.mean_net(observations)
        std = self._current_std().expand_as(mean)
        self._action_mean = mean
        self._distribution = Normal(mean, std)
        return self._distribution

    def sample(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self._build_distribution(observations)
        actions = distribution.sample()
        log_prob = distribution.log_prob(actions).sum(dim=-1, keepdim=True)
        return actions, log_prob

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        if self._distribution is None:
            raise RuntimeError("Call sample() before querying action log probabilities.")
        return self._distribution.log_prob(actions).sum(dim=-1, keepdim=True)

    def log_prob_and_entropy(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self._build_distribution(observations)
        log_prob = distribution.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = distribution.entropy().sum(dim=-1).mean()
        return log_prob, entropy

    @property
    def action_mean(self) -> torch.Tensor | None:
        return self._action_mean

    @property
    def action_std(self) -> torch.Tensor:
        return self._current_std()

    def get_std(self) -> torch.Tensor:
        return self._current_std()

    @property
    def entropy(self) -> torch.Tensor:
        if self._distribution is None:
            return torch.tensor(0.0)
        return self._distribution.entropy().sum(dim=-1).mean()

    def reset(self, dones=None):
        del dones


class ValueFunction(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        activation: str,
    ):
        super().__init__()
        self.value_net = MLP(obs_dim, hidden_dims, 1, activation=activation)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.value_net(observations)


class ActorCriticMLP(nn.Module):
    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: list[int] | tuple[int, ...] = (128, 128, 128),
        critic_hidden_dims: list[int] | tuple[int, ...] = (128, 128, 128),
        init_noise_std: float = 1.0,
        activation: str = "elu",
    ):
        super().__init__()
        self.actor = GaussianPolicy(
            obs_dim=num_actor_obs,
            action_dim=num_actions,
            hidden_dims=actor_hidden_dims,
            init_std=init_noise_std,
            activation=activation,
        )
        self.critic = ValueFunction(
            obs_dim=num_critic_obs,
            hidden_dims=critic_hidden_dims,
            activation=activation,
        )

    def act(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor.sample(observations)[0]

    def evaluate(self, critic_observations: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_observations)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.actor.get_actions_log_prob(actions)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor.mean_net(observations)

    def reset(self, dones=None):
        self.actor.reset(dones)
