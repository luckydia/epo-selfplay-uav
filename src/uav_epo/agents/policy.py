"""FiLM-conditioned UAV actor and critic."""


import math

from torch.distributions import Normal
import torch
import torch.nn as nn

from ..config import FILM_INIT_STD, HIDDEN, HIDDEN_LAYERS, INIT_LOG_STD, LOG_STD_MAX, LOG_STD_MIN

class FiLMMLP(nn.Module):
    """MLP whose hidden layers are modulated by the latent: h = tanh(W h) * (1 + gamma(phi)) + beta(phi) (FiLM).
    A latent that is only appended to the input is easy to ignore; modulating every hidden layer makes it matter."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, latent_dim: int, out_gain: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.film = nn.ModuleList()
        d = in_dim
        for _ in range(HIDDEN_LAYERS):
            lin = nn.Linear(d, hidden)
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            head = nn.Linear(latent_dim, 2 * hidden)
            nn.init.normal_(head.weight, std=FILM_INIT_STD)
            nn.init.zeros_(head.bias)
            self.layers.append(lin)
            self.film.append(head)
            d = hidden
        self.out = nn.Linear(d, out_dim)
        nn.init.orthogonal_(self.out.weight, gain=out_gain)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        h = obs
        for lin, head in zip(self.layers, self.film):
            gamma, beta = head(phi).chunk(2, dim=-1)
            h = torch.tanh(lin(h)) * (1.0 + gamma) + beta
        return self.out(h)

class LatentActorCritic(nn.Module):
    """Actor and critic do not share parameters (as in GigaFlow); both are FiLM-conditioned on phi (EPO)."""

    def __init__(self, obs_dim: int, action_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.actor = FiLMMLP(obs_dim, HIDDEN, action_dim, latent_dim, out_gain=0.01)
        self.critic = FiLMMLP(obs_dim, HIDDEN, 1, latent_dim, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((action_dim,), INIT_LOG_STD))
        self.std_cap = 10.0                       # upper bound on the std, annealed by the trainer (not a parameter)

    def _dist(self, obs: torch.Tensor, phi: torch.Tensor) -> Normal:
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().clamp(max=self.std_cap)
        return Normal(self.actor(obs, phi), std)

    def mean_action(self, obs: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        return self.actor(obs, phi)

    def value(self, obs: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        return self.critic(obs, phi).squeeze(-1)

    def inference_action(self, obs: torch.Tensor, phi: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        """Choose an action without computing training statistics."""
        return self.mean_action(obs, phi) if deterministic else self._dist(obs, phi).sample()

    def act(self, obs: torch.Tensor, phi: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the RAW (unclipped) Gaussian sample; the environment clips it. log_prob matches the sample."""
        dist = self._dist(obs, phi)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), self.critic(obs, phi).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, phi: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs, phi)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.critic(obs, phi).squeeze(-1)
