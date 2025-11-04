import gymnasium as gym
from gymnasium.spaces import Space, Box
import gymnasium.spaces as spaces
import numpy as np
from dataclasses import dataclass
from typing import Optional

from utils.graph import GraphSpec
from utils.thisthing import qaoa_energy

@dataclass
class QAOAEnvConfig:
    graph: GraphSpec
    p: int
    step_scale: float = 0.1
    clip_params: bool = True
    max_steps: int = 64
    use_aer: bool = False
    noise: Optional[object] = None
    shots: Optional[int] = None

class QAOAParamEnv(gym.Env):
    """
    Continuous-control environment:
      - Observation: concatenated [gammas, betas] in R^{2p}
      - Action: delta parameters in R^{2p} (scaled by step_scale)
      - Reward: negative expected energy (maximize reward -> minimize energy)
    """
    metadata = {"render.modes": []}

    def __init__(self, cfg: QAOAEnvConfig):
        super().__init__()
        self.cfg = cfg
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(4*cfg.p,), dtype=np.float32)
        self.action_space: Box = spaces.Box(low=-1.0, high=1.0, shape=(2*cfg.p,), dtype=np.float32)
        self._t = 0
        self._params = None
        self._last_energy = None

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)
        self._params = rng.uniform(low=-np.pi, high=np.pi, size=(2*self.cfg.p,)).astype(np.float32)
        self._t = 0
        self._last_energy = self._energy(self._params)
        return self._obs_vec(), {}

    def _obs_vec(self):
        if self._params is None:
            raise RuntimeError("Environment parameters not initialized. Call reset() before accessing observation vector.")
        x = self._params.astype(np.float32)
        s = np.stack([np.sin(x), np.cos(x)], axis=-1).reshape(-1).astype(np.float32)
        return s

    def step(self, action: np.ndarray):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        if self._params is None:
            raise RuntimeError("Environment parameters not initialized. Call reset() before accessing observation vector.")
        self._params = self._params + self.cfg.step_scale * action
        self._params = (self._params + np.pi) % (2*np.pi) - np.pi
        prev_energy = self._last_energy
        energy = self._energy(self._params)
        if prev_energy is None:
            raise RuntimeError("Environment parameters not initialized. Call reset() before accessing observation vector.")
        improv = prev_energy - energy
        self._last_energy = energy

        reward = float(improv)
        self._t += 1
        terminated = False
        truncated = self._t >= self.cfg.max_steps
        if truncated:
            reward += -float(energy)

        info = {"energy": float(energy)}
        return self._obs_vec(), reward, terminated, truncated, info


    def _energy(self, params: np.ndarray) -> float:
        p = self.cfg.p
        gammas = params[:p]
        betas = params[p:]
        return qaoa_energy(self.cfg.graph.n, self.cfg.graph.edges, p, gammas.tolist(), betas.tolist(),
                           use_aer=self.cfg.use_aer, noise_model=self.cfg.noise, shots=self.cfg.shots)

class QAOAOneShotEnv(gym.Env):
    """
    Single-step bandit:
      - Observation: zeros (or graph stats if you later add them)
      - Action: full parameter vector [gammas, betas] in R^{2p}
      - Step terminates immediately. Reward = -energy(params)
    """
    metadata = {}

    def __init__(self, cfg: QAOAEnvConfig):
        super().__init__()
        self.cfg = cfg
        self.observation_space = spaces.Box(low=0.0, high=0.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-np.pi, high=np.pi, shape=(2*cfg.p,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        return np.zeros((1,), dtype=np.float32), {}

    def step(self, action: np.ndarray):
        params = (action.astype(np.float32) + np.pi) % (2*np.pi) - np.pi
        p = self.cfg.p
        gammas, betas = params[:p], params[p:]
        energy = qaoa_energy(
            self.cfg.graph.n, self.cfg.graph.edges, p, gammas.tolist(), betas.tolist(),
            use_aer=self.cfg.use_aer, noise_model=self.cfg.noise, shots=self.cfg.shots
        )
        reward = -float(energy)
        info = {"energy": float(energy), "params": params}
        terminated = True
        truncated = False
        obs = np.zeros((1,), dtype=np.float32)
        return obs, reward, terminated, truncated, info
