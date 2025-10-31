"""
Evaluation harness for systematic benchmarking.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from env import EdgeThermalEnv


class Evaluator:
    """Evaluates controllers across multiple workloads and configurations."""

    def __init__(self):
        self.results = []

    def evaluate_controller(self, env_config: Dict[str, Any], agent,
                            num_episodes: int = 5) -> Dict[str, Any]:
        """Evaluate a controller."""
        env = EdgeThermalEnv(env_config)

        all_rewards = []
        all_slo_misses = []
        all_energies = []
        all_throttles = []
        all_latencies = []
        all_max_temps = []

        for ep in range(num_episodes):
            obs = env.reset()
            done = False
            ep_reward = 0.0

            while not done:
                if hasattr(agent, 'get_action'):
                    action = agent.get_action(obs, dt=env_config.get('dt', 1.0))
                else:
                    action, _ = agent.predict(obs, deterministic=True)

                obs, reward, done, _ = env.step(action)
                ep_reward += reward

            metrics = env.get_metrics()
            all_rewards.append(ep_reward)
            all_slo_misses.append(metrics['slo_miss_rate'])
            all_energies.append(metrics['total_energy'])
            all_throttles.append(metrics['n_throttle_events'])
            all_latencies.append(metrics['avg_latency'])
            all_max_temps.append(metrics['max_temp'])

        result = {
            'workload': env_config.get('workload_type', 'unknown'),
            'ambient_temp': env_config.get('ambient_temp', 25),
            'power_cap': env_config.get('power_cap', 500),
            'reward_mean': np.mean(all_rewards),
            'reward_std': np.std(all_rewards),
            'slo_miss_mean': np.mean(all_slo_misses),
            'slo_miss_std': np.std(all_slo_misses),
            'energy_mean': np.mean(all_energies),
            'energy_std': np.std(all_energies),
            'throttle_mean': np.mean(all_throttles),
            'throttle_std': np.std(all_throttles),
            'latency_mean': np.mean(all_latencies),
            'latency_std': np.std(all_latencies),
            'max_temp_mean': np.mean(all_max_temps),
            'max_temp_std': np.std(all_max_temps),
        }

        self.results.append(result)
        return result

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to pandas DataFrame."""
        return pd.DataFrame(self.results)

    def save_results(self, path: str):
        """Save results to CSV."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
