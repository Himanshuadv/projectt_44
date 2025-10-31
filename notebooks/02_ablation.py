"""
Ablation study: analyze the effect of reward terms.
"""

import numpy as np
from env import EdgeThermalEnv
from agents import PPOAgent
import pandas as pd
import matplotlib.pyplot as plt


def run_ablation_study():
    """Run reward term ablation."""

    base_config = {
        'seed': 42,
        'episode_length': 1800,
        'dt': 1.0,
        'workload_type': 'poisson_high',
        'ambient_temp': 30.0,
        'power_cap': 400.0,
        'n_replicas_init': 4,
        'n_replicas_min': 1,
        'n_replicas_max': 16,
        'thermal_time_constant': 300,
        'device_configs': {
            'CPU': {'idle_power': 10, 'peak_power': 50},
            'GPU': {'idle_power': 15, 'peak_power': 100},
            'NPU': {'idle_power': 5, 'peak_power': 40}
        },
        'lambda_low': 0.5,
        'lambda_high': 2.0,
    }

    ablations = {
        'baseline': {'w1': 1.0, 'w2': 0.5, 'w3': 1.0, 'w4': 0.2},
        'no_energy': {'w1': 1.0, 'w2': 0.0, 'w3': 1.0, 'w4': 0.2},
        'no_thermal': {'w1': 1.0, 'w2': 0.5, 'w3': 0.0, 'w4': 0.2},
        'slo_only': {'w1': 1.0, 'w2': 0.0, 'w3': 0.0, 'w4': 0.0},
    }

    results = []

    for ablation_name, reward_weights in ablations.items():
        print(f"Running ablation: {ablation_name}")

        config = base_config.copy()
        config['reward_weights'] = reward_weights

        env = EdgeThermalEnv(config)
        agent = PPOAgent(env, {'lr': 3e-4, 'n_steps': 512, 'batch_size': 64})
        agent.learn(total_timesteps=50000)

        obs = env.reset()
        done = False
        total_reward = 0

        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward

        metrics = env.get_metrics()
        results.append({
            'ablation': ablation_name,
            'slo_miss': metrics['slo_miss_rate'],
            'energy': metrics['total_energy'],
            'throttle': metrics['n_throttle_events'],
            'latency': metrics['avg_latency'],
            'reward': total_reward
        })

    df = pd.DataFrame(results)
    print(df)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for i, metric in enumerate(['slo_miss', 'energy', 'throttle', 'latency']):
        ax = axes[i // 2, i % 2]
        df.plot(x='ablation', y=metric, kind='bar', ax=ax, legend=False)
        ax.set_title(f'{metric.upper()}', fontweight='bold')
        ax.set_ylabel('Value')
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('ablation_results.png', dpi=300, bbox_inches='tight')
    print("Saved ablation figure to ablation_results.png")


if __name__ == '__main__':
    run_ablation_study()
