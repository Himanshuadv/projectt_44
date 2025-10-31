"""
Quick start demo: 5-minute end-to-end example.
"""

import sys
sys.path.insert(0, '.')

from env import EdgeThermalEnv
from agents import PPOAgent, HybridPIDController
import numpy as np
import matplotlib.pyplot as plt

print("="*70)
print("EDGE THERMAL RL - QUICK START DEMO (5 minutes)")
print("="*70)

print("\n[1/4] Setting up environment...")
config = {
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
    'reward_weights': {'w1': 1.0, 'w2': 0.5, 'w3': 1.0, 'w4': 0.2},
    'lambda_low': 0.5,
    'lambda_high': 2.0,
    'service_light': 10.0,
    'service_mid': 30.0,
    'service_heavy': 60.0,
    'slo': 120.0,
}

env = EdgeThermalEnv(config)
print(f"✓ Environment ready: obs_dim={env.observation_space.shape[0]}, action_dim={env.action_space.shape[0]}")

print("\n[2/4] Training PPO agent (10k steps)...")
agent = PPOAgent(env, {
    'lr': 3e-4,
    'n_steps': 512,
    'batch_size': 64,
    'n_epochs': 10
})
agent.learn(total_timesteps=10000)
print("✓ Training complete")

print("\n[3/4] Evaluating agent...")
obs, info = env.reset()  # ← FIXED: Unpack tuple (obs, info)
done = False
step_count = 0

while not done:
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)  # ← FIXED: Unpack 5 values
    step_count += 1

metrics = env.get_metrics()
print(f"✓ Evaluation complete ({step_count} steps)")
print(f"  - SLO Miss Rate: {metrics['slo_miss_rate']:.4f} (target < 0.05)")
print(f"  - Energy Used: {metrics['total_energy']:.1f} Wh")
print(f"  - Thermal Events: {metrics['n_throttle_events']}")
print(f"  - Avg Latency: {metrics['avg_latency']:.2f}s")

print("\n[4/4] Generating visualization...")
history = env.history
steps = [h['step'] for h in history]
queue_lens = [h['queue_len'] for h in history]
powers = [h['power'] for h in history]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))

ax1.plot(steps, queue_lens, 'b-', linewidth=2, label='Queue')
ax1.set_ylabel('Queue Length', fontweight='bold')
ax1.set_title('Queue Length & Power Over Time', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(steps, powers, 'r-', linewidth=2, label='Power')
ax2.set_xlabel('Step', fontweight='bold')
ax2.set_ylabel('Power (W)', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('demo_results.png', dpi=150, bbox_inches='tight')
print("✓ Figure saved to demo_results.png")

print("\n" + "="*70)
print("DEMO COMPLETE!")
print("="*70)
print("\nNext steps:")
print("  1. Run full experiments: python train/run_experiment.py --config configs/default.yaml")
print("  2. Generate plots: python eval/generate_plots.py --results results/results.csv")
print("="*70)
