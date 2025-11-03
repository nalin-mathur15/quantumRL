# =============================
# BEGIN: rlqopt/algos/ppo.py
# =============================
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass

@dataclass
class PPOConfig:
    obs_dim: int
    act_dim: int
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    target_kl: float = 0.01
    train_iters: int = 80
    minibatch: int = 2048
    epochs: int = 10
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5

class MLP(nn.Module):
    def __init__(self, inp, out, hidden=(128,128), act=nn.Tanh, last_act=None):
        super().__init__()
        layers = []
        prev = inp
        for h in hidden:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        layers += [nn.Linear(prev, out)]
        if last_act:
            layers += [last_act()]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class PPOAgent:
    def __init__(self, cfg: PPOConfig, device: str = "cpu"):
        self.device = device
        self.pi = MLP(cfg.obs_dim, cfg.act_dim, hidden=(128,128))
        self.log_std = nn.Parameter(torch.full((cfg.act_dim,), -0.3))
        self.vf = MLP(cfg.obs_dim, 1, hidden=(128,128))
        self.pi.to(device); self.vf.to(device)
        self.opt_pi = optim.Adam(list(self.pi.parameters()) + [self.log_std], lr=cfg.lr)
        self.opt_vf = optim.Adam(self.vf.parameters(), lr=cfg.lr)
        self.cfg = cfg

    def act(self, obs: torch.Tensor):
        mu = self.pi(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mu, std)
        act = dist.sample()
        logp = dist.log_prob(act).sum(-1)
        return act, logp, mu, std

    def logp(self, obs, act):
        mu = self.pi(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mu, std)
        return dist.log_prob(act).sum(-1)

    def value(self, obs):
        return self.vf(obs).squeeze(-1)

    def update(self, buf):
        cfg = self.cfg
        obs = torch.as_tensor(buf['obs'], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(buf['act'], dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(buf['adv'], dtype=torch.float32, device=self.device)
        ret = torch.as_tensor(buf['ret'], dtype=torch.float32, device=self.device)
        logp_old = torch.as_tensor(buf['logp'], dtype=torch.float32, device=self.device)

        # Normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(cfg.epochs):
            idx = torch.randperm(obs.shape[0], device=self.device)
            for start in range(0, obs.shape[0], cfg.minibatch):
                sl = idx[start:start+cfg.minibatch]
                o, a, a_adv, a_ret, lp_old = obs[sl], act[sl], adv[sl], ret[sl], logp_old[sl]
                v = self.value(o)
                lp = self.logp(o, a)
                ratio = torch.exp(lp - lp_old)
                clip_adv = torch.clamp(ratio, 1-cfg.clip_ratio, 1+cfg.clip_ratio) * a_adv
                loss_pi = -(torch.min(ratio * a_adv, clip_adv)).mean()
                # entropy bonus
                mu = self.pi(o)
                std = torch.exp(self.log_std)
                dist = torch.distributions.Normal(mu, std)
                ent = dist.entropy().sum(-1).mean()
                loss_pi = loss_pi - cfg.ent_coef * ent

                loss_v = ((v - a_ret) ** 2).mean() * cfg.vf_coef

                self.opt_pi.zero_grad(); loss_pi.backward()
                nn.utils.clip_grad_norm_(list(self.pi.parameters()) + [self.log_std], cfg.max_grad_norm)
                self.opt_pi.step()

                self.opt_vf.zero_grad(); loss_v.backward()
                nn.utils.clip_grad_norm_(self.vf.parameters(), cfg.max_grad_norm)
                self.opt_vf.step()
