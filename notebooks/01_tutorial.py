"""
Tutorial: End-to-end RL training and evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
from env import EdgeThermalEnv
from agents import PPOAgent
import logging

logging.basicConfig(level=logging.INFO)

print("="*60)
print("Step 1: Environment Setup")
print("="*60)

env_config = {
    'seed': 42,
    'episode_length': 600,
    'dt': 1.0,
    'workload_type': 'poisson_low',
    'ambient_temp': 25.0,
    'power_cap': 500.0,
    'n_replicas_init': 4,
    'n_replicas_min': 1,
    'n_replicas_max': 16,
    'thermal_time_constant': 300,
    'device_configs': {
        'CPU': {'idle_power': 10, 'peak_power': 50},
        'GPU': {'idle_power': 15, 'peak_power': 100},
        'NPU': {'idle_power': 5, 'peak_power': 40}
    },
    'dvfs_bins': {
        'CPU': [0.5, 0.7, 0.9, 1.0],
        'GPU': [0.4, 0.6, 0.8, 1.0],
        'NPU': [0.6, 0.8, 1.0]
    },
    'reward_weights': {'w1': 1.0, 'w2': 0.5, 'w3': 1.0, 'w4': 0.2},
    'lambda_low': 0.5,
    'lambda_high': 2.0,
    'service_light': 10.0,
    'service_mid': 30.0,
    'service_heavy': 60.0,
    'slo': 120.0,
    'job_dist': {'light': 0.3, 'mid': 0.5, 'heavy': 0.2}
}

env = EdgeThermalEnv(env_config)
print(f"Environment created: {env.observation_space.shape[0]}-dim observation")
print(f"Action space: {env.action_space.shape}")

print("\n" + "="*60)
print("Step 2: Train PPO Agent")
print("="*60)

agent_config = {
    'lr': 3e-4,
    'n_steps': 512,
    'batch_size': 64,
    'n_epochs': 10,
    'clip_range': 0.2
}

agent = PPOAgent(env, agent_config)
print("PPO agent initialized. Training for 20k timesteps...")

agent.learn(total_timesteps=20000)
print("Training complete!")

print("\n" + "="*60)
print("Step 3: Evaluate Agent")
print("="*60)

obs = env.reset()
done = False
episode_reward = 0
step_count = 0

while not done:
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, done, _ = env.step(action)
    episode_reward += reward
    step_count += 1

metrics = env.get_metrics()
print(f"Episode completed in {step_count} steps")
print(f"Total reward: {episode_reward:.2f}")
print(f"SLO miss rate: {metrics['slo_miss_rate']:.4f}")
print(f"Energy consumed: {metrics['total_energy']:.2f} Wh")
print(f"Thermal throttle events: {metrics['n_throttle_events']}")
print(f"Average latency: {metrics['avg_latency']:.2f}s")

print("\n" + "="*60)
print("Step 4: Visualize Results")
print("="*60)

history = env.history
steps = [h['step'] for h in history]
queue_lens = [h['queue_len'] for h in history]
powers = [h['power'] for h in history]
rewards = [h['reward'] for h in history]

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0, 0].plot(steps, queue_lens, 'b-', linewidth=2)
axes[0, 0].set_title('Queue Length Over Time', fontweight='bold')
axes[0, 0].set_ylabel('Queue Length')
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(steps, powers, 'r-', linewidth=2)
axes[0, 1].set_title('Power Consumption Over Time', fontweight='bold')
axes[0, 1].set_ylabel('Power (W)')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(steps, rewards, 'g-', linewidth=2)
axes[1, 0].set_title('Reward Over Time', fontweight='bold')
axes[1, 0].set_ylabel('Reward')
axes[1, 0].set_xlabel('Step')
axes[1, 0].grid(True, alpha=0.3)

temps = []
for h in history:
    temps.extend(h['temps'].values())

axes[1, 1].hist(temps, bins=30, color='orange', edgecolor='black', alpha=0.7)
axes[1, 1].axvline(x=85, color='red', linestyle='--', linewidth=2, label='Thermal Limit')
axes[1, 1].set_title('Temperature Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Temperature (°C)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('tutorial_results.png', dpi=300, bbox_inches='tight')
print("Saved figure to tutorial_results.png")
plt.show()

print("\n" + "="*60)
print("Tutorial Complete!")
print("="*60)
