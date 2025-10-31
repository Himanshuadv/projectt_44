"""
Training loop and experiment runner.
"""

import numpy as np
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class Trainer:
    """Handles training and evaluation of agents."""

    def __init__(self, env_config: Dict[str, Any], agent_type: str, agent_config: Dict[str, Any]):
        from env import EdgeThermalEnv
        from agents import PPOAgent, SACAgent, HierarchicalAgent, HybridPIDController

        self.env_config = env_config
        self.agent_type = agent_type
        self.agent_config = agent_config

        self.env = EdgeThermalEnv(env_config)

        if agent_type == 'ppo':
            self.agent = PPOAgent(self.env, agent_config)
        elif agent_type == 'sac':
            self.agent = SACAgent(self.env, agent_config)
        elif agent_type == 'hrl':
            self.agent = HierarchicalAgent(self.env, agent_config)
        elif agent_type == 'hybrid_pid':
            self.agent = HybridPIDController(agent_config)
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")

        self.training_history = []
        self.eval_results = []

    def train(self, num_episodes: int = 100, total_timesteps: int = None):
        """Train agent."""
        if total_timesteps is None:
            total_timesteps = num_episodes * self.env_config.get('episode_length', 3600)

        if self.agent_type == 'hybrid_pid':
            logger.info("Classical controller doesn't require training.")
            return

        logger.info(f"Training {self.agent_type} for {total_timesteps} timesteps")
        self.agent.learn(total_timesteps)
        logger.info("Training complete")

    def evaluate(self, num_episodes: int = 10) -> Dict[str, float]:
        """Evaluate agent."""
        rewards = []
        slo_misses = []
        energies = []
        throttle_counts = []
        latencies = []

        for ep in range(num_episodes):
            obs = self.env.reset()
            done = False
            ep_reward = 0.0

            while not done:
                if self.agent_type == 'hybrid_pid':
                    action = self.agent.get_action(obs, dt=self.env_config.get('dt', 1.0))
                else:
                    action, _ = self.agent.predict(obs, deterministic=True)

                obs, reward, done, _ = self.env.step(action)
                ep_reward += reward

            rewards.append(ep_reward)
            metrics = self.env.get_metrics()
            slo_misses.append(metrics['slo_miss_rate'])
            energies.append(metrics['total_energy'])
            throttle_counts.append(metrics['n_throttle_events'])
            latencies.append(metrics['avg_latency'])

        results = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_slo_miss': np.mean(slo_misses),
            'std_slo_miss': np.std(slo_misses),
            'mean_energy': np.mean(energies),
            'std_energy': np.std(energies),
            'mean_throttle': np.mean(throttle_counts),
            'std_throttle': np.std(throttle_counts),
            'mean_latency': np.mean(latencies),
            'std_latency': np.std(latencies),
        }

        self.eval_results.append(results)
        return results

    def save_agent(self, path: str):
        if self.agent_type != 'hybrid_pid':
            self.agent.save(path)
        logger.info(f"Agent saved to {path}")

    def load_agent(self, path: str):
        if self.agent_type != 'hybrid_pid':
            self.agent.load(path)
        logger.info(f"Agent loaded from {path}")
