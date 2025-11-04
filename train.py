import os
import time
import math
import json
import click
import numpy as np
import torch
from tqdm import trange

from envs.qaoa_env import QAOAParamEnv, QAOAEnvConfig, QAOAOneShotEnv
from utils.graph import erdos_renyi, ring
from algos.thing import PPOAgent, PPOConfig
from utils.noise import make_depolarizing_noise
from utils.thisthing import qaoa_energy


def make_graph(edges: str, n: int, prob: float, seed: int | None):
    if edges == "erdos":
        return erdos_renyi(n, prob, seed)
    elif edges == "ring":
        return ring(n)
    else:
        raise ValueError("edges must be 'erdos' or 'ring'")


@click.command()
@click.option('--n', type=int, default=10)
@click.option('--p', type=int, default=2)
@click.option('--edges', type=str, default='erdos')
@click.option('--prob', type=float, default=0.3)
@click.option('--episodes', type=int, default=2000)
@click.option('--horizon', type=int, default=64)
@click.option('--seed', type=int, default=42)
@click.option('--lr', type=float, default=3e-4)
@click.option('--wandb', type=int, default=0)
@click.option('--device', type=str, default='cpu')
@click.option('--noise', type=str, default='')
@click.option('--shots', type=int, default=0)
@click.option('--save', type=str, default='runs/qaoa_ppo.pt')
@click.option('--eval_every', type=int, default=100)
@click.option('--er_trials', type=int, default=64)
@click.option('--step_scale', type=float, default=0.1)
@click.option('--clip_params/--no-clip_params', default=True)
@click.option('--use_aer/--no-aer', default=False)
@click.option('--oneshot/--no-oneshot', default=True)

def main(n, p, edges, prob, episodes, horizon, seed, lr, wandb, device, noise, shots, save,
         eval_every, er_trials, step_scale, clip_params, use_aer, oneshot):
    try:
        import wandb as _wandb
        WANDB_OK = bool(wandb)
    except Exception:
        WANDB_OK = False
    if WANDB_OK:
        _wandb.init(project="rl-qaoa-optimizer", config=dict(n=n, p=p, edges=edges, prob=prob,
                                                               episodes=episodes, horizon=horizon, seed=seed))

    graph = make_graph(edges, n, prob, seed)
    nm = None
    if noise:
        kind, val = noise.split(':')
        if kind == 'depol':
            nm = make_depolarizing_noise(float(val))
    cfg = QAOAEnvConfig(
        graph=graph, p=p, max_steps=horizon,
        step_scale=step_scale, clip_params=clip_params,
        use_aer=use_aer, noise=nm, shots=(shots or None)
        )
    env = QAOAOneShotEnv(cfg) if oneshot else QAOAParamEnv(cfg)
    if oneshot:
        obs_dim = 1
        act_dim = 2*p
        horizon = 1
    else:
        obs_dim = 2*p
        act_dim = 2*p

    agent = PPOAgent(PPOConfig(
                    obs_dim=obs_dim,
                    act_dim=act_dim,
                    lr=lr,
                    epochs=30,
                    minibatch=256,
                    ent_coef=0.02
                    ),
                device=device
            )


    rng = np.random.default_rng(seed)

    def rollout(target_batch=2048):
        obs_buf, act_buf, rew_buf, val_buf, logp_buf, done_buf = [], [], [], [], [], []
        samples = 0
        min_energy = float('inf')

        while samples < target_batch:
            obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000_000)))
            for t in range(env.cfg.max_steps):
                ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    act, logp, _, _ = agent.act(ot)
                    val = agent.value(ot)
                act_np = act.squeeze(0).cpu().numpy()
                next_obs, rew, term, trunc, info = env.step(act_np)

                obs_buf.append(obs)
                act_buf.append(act_np)
                rew_buf.append(rew)
                val_buf.append(float(val.item()))
                logp_buf.append(float(logp.item()))
                done = term or trunc
                done_buf.append(done)

                if "energy" in info:
                    min_energy = min(min_energy, info["energy"])

                obs = next_obs
                samples += 1
                if done:
                    break

        adv_buf, ret_buf = [], []
        last_adv = 0.0
        gamma, lam = 0.99, 0.95
        next_vals = val_buf[1:] + [0.0]
        for t in reversed(range(len(rew_buf))):
            delta = rew_buf[t] + gamma * next_vals[t] - val_buf[t]
            last_adv = delta + gamma * lam * last_adv * (0.0 if done_buf[t] else 1.0)
            adv_buf.append(last_adv)
            ret_buf.append(last_adv + val_buf[t])
        adv_buf.reverse(); ret_buf.reverse()

        buf = {
            'obs': np.array(obs_buf, dtype=np.float32),
            'act': np.array(act_buf, dtype=np.float32),
            'adv': np.array(adv_buf, dtype=np.float32),
            'ret': np.array(ret_buf, dtype=np.float32),
            'logp': np.array(logp_buf, dtype=np.float32),
        }
        return buf, {"min_energy": min_energy}


    os.makedirs(os.path.dirname(save), exist_ok=True)

    best_energy = float('inf')
    for ep in trange(episodes, desc="Training"):
        buf, info = rollout(target_batch=2048)
        minEnergy = info["min_energy"]
        agent.update(buf)
        if (ep+1) % eval_every == 0:
            eval_e = evaluate_agent(env, agent, tries=er_trials, device=device)
            best_energy = min(best_energy, eval_e)
            if WANDB_OK:
                _wandb.log({"eval_energy": eval_e, "best_energy": best_energy, "last_info_energy": info.get("energy", None)}, step=ep+1)
            torch.save({"pi": agent.pi.state_dict(), "vf": agent.vf.state_dict(), "log_std": agent.log_std.detach().cpu()}, save)
    print(f"min energy: {minEnergy}")
    print(f"Training complete. Best eval energy ~ {best_energy:.4f}")


def evaluate_agent(env, agent, tries=64, device='cpu'):
    import numpy as np
    energies = []
    for _ in range(tries):
        obs, _ = env.reset()
        with torch.no_grad():
            if getattr(env, "action_space", None) and env.action_space.shape[0] == 2*env.cfg.p and env.cfg.max_steps == 1:
                ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                mu = agent.pi(ot)
                act = mu.squeeze(0).cpu().numpy()
                _, _, _, _, info = env.step(act)
            else:
                for t in range(env.cfg.max_steps):
                    ot = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    mu = agent.pi(ot)
                    act = mu.squeeze(0).cpu().numpy()
                    obs, _, term, trunc, info = env.step(act)
                    if term or trunc:
                        break
        energies.append(info.get("energy", np.nan))
    return float(np.nanmean(energies))


if __name__ == '__main__':
    main()
