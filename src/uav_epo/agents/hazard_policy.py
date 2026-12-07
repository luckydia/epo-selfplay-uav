"""Actor and critic for learned hazards."""


import math

from torch.distributions import Normal
import torch
import torch.nn as nn

from ..config import HIDDEN, HIDDEN_LAYERS

def _mlp(in_dim: int, hidden: int, out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(HIDDEN_LAYERS):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    last = nn.Linear(d, out_dim)
    layers.append(last)
    net = nn.Sequential(*layers)
    for mod in net:
        if isinstance(mod, nn.Linear):
            nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(mod.bias)
    nn.init.orthogonal_(last.weight, gain=out_gain)
    return net

class HazardActorCritic(nn.Module):
    """PPO actor-critic shared by one hazard class across all environments."""

    def __init__(self, obs_dim: int = 8, action_dim: int = 3) -> None:
        super().__init__()
        hidden = min(HIDDEN, 128)
        self.actor = _mlp(obs_dim, hidden, action_dim, 0.01)
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def _dist(self, obs: torch.Tensor) -> Normal:
        return Normal(self.actor(obs), self.log_std.clamp(-4.0, 1.0).exp())

    def inference_action(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        return self.actor(obs) if deterministic else self._dist(obs).sample()

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), self.critic(obs).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.critic(obs).squeeze(-1)
