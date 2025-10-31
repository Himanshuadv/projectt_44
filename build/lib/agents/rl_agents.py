"""
RL agents: PPO, SAC, Hierarchical RL wrappers.
"""

import numpy as np
from typing import Dict, Any, Tuple
from stable_baselines3 import PPO, SAC


class PPOAgent:
    """Wrapper for PPO agent."""

    def __init__(self, env, config: Dict[str, Any]):
        self.env = env
        self.config = config

        self.model = PPO(
            "MlpPolicy", env,
            learning_rate=config.get('lr', 3e-4),
            n_steps=config.get('n_steps', 2048),
            batch_size=config.get('batch_size', 64),
            n_epochs=config.get('n_epochs', 10),
            clip_range=config.get('clip_range', 0.2),
            verbose=0
        )

    def learn(self, total_timesteps: int):
        self.model.learn(total_timesteps=total_timesteps)

    def predict(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Any]:
        return self.model.predict(obs, deterministic=deterministic)

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str):
        self.model = PPO.load(path)


class SACAgent:
    """Wrapper for SAC agent."""

    def __init__(self, env, config: Dict[str, Any]):
        self.env = env
        self.config = config

        self.model = SAC(
            "MlpPolicy", env,
            learning_rate=config.get('lr', 3e-4),
            batch_size=config.get('batch_size', 256),
            buffer_size=config.get('buffer_size', int(1e6)),
            verbose=0
        )

    def learn(self, total_timesteps: int):
        self.model.learn(total_timesteps=total_timesteps)

    def predict(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Any]:
        return self.model.predict(obs, deterministic=deterministic)

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str):
        self.model = SAC.load(path)


class HierarchicalAgent:
    """Hierarchical RL: high-level autoscaler + low-level DVFS controller."""

    def __init__(self, env, config: Dict[str, Any]):
        self.env = env
        self.config = config
        self.high_level_step = config.get('high_level_step', 10)
        self.step_count = 0
        self.cached_high_action = np.array([0.0])

        self.high_model = PPO(
            "MlpPolicy", env,
            learning_rate=config.get('high_lr', 3e-4),
            n_steps=config.get('high_n_steps', 1024),
            verbose=0
        )

        self.low_model = SAC(
            "MlpPolicy", env,
            learning_rate=config.get('low_lr', 3e-4),
            batch_size=config.get('low_batch_size', 128),
            verbose=0
        )

    def learn(self, total_timesteps: int):
        self.high_model.learn(total_timesteps=total_timesteps // 2)
        self.low_model.learn(total_timesteps=total_timesteps // 2)

    def predict(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Any]:
        if self.step_count % self.high_level_step == 0:
            high_action, _ = self.high_model.predict(obs, deterministic=deterministic)
            self.cached_high_action = high_action

        low_action, _ = self.low_model.predict(obs, deterministic=deterministic)

        combined_action = np.concatenate([
            [self.cached_high_action[0]],
            low_action[1:]
        ]).astype(np.float32)

        self.step_count += 1
        return combined_action, None

    def save(self, path: str):
        self.high_model.save(f"{path}_high")
        self.low_model.save(f"{path}_low")

    def load(self, path: str):
        self.high_model = PPO.load(f"{path}_high")
        self.low_model = SAC.load(f"{path}_low")
