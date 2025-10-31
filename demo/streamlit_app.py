"""
Interactive Streamlit web application for policy visualization.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from env import EdgeThermalEnv
from agents import PPOAgent, HybridPIDController

st.set_page_config(page_title="Edge Thermal RL", layout="wide")
st.title("🌡️ Edge Server Thermal Control Dashboard")

st.sidebar.header("Configuration")
workload_type = st.sidebar.selectbox(
    "Workload Type",
    ["poisson_low", "poisson_high", "bursty", "trace"]
)
ambient_temp = st.sidebar.slider("Ambient Temp (°C)", 15, 45, 25)
power_cap = st.sidebar.slider("Power Cap (W)", 200, 800, 500, step=50)

controller_type = st.sidebar.selectbox(
    "Controller Type",
    ["Threshold+PID", "PPO Agent (demo)"]
)

env_config = {
    'seed': 42,
    'episode_length': 1800,
    'dt': 1.0,
    'workload_type': workload_type,
    'ambient_temp': ambient_temp,
    'power_cap': power_cap,
    'n_replicas_init': 4,
    'n_replicas_min': 1,
    'n_replicas_max': 16,
    'device_configs': {
        'CPU': {'idle_power': 10, 'peak_power': 50},
        'GPU': {'idle_power': 15, 'peak_power': 100},
        'NPU': {'idle_power': 5, 'peak_power': 40}
    },
    'reward_weights': {'w1': 1.0, 'w2': 0.5, 'w3': 1.0, 'w4': 0.2}
}

env = EdgeThermalEnv(env_config)

if st.sidebar.button("🚀 Run Simulation"):
    with st.spinner("Running simulation..."):
        obs = env.reset()
        done = False

        if controller_type == "Threshold+PID":
            controller = HybridPIDController({
                'queue_high': 10,
                'queue_low': 3,
                'pid_kp': 0.1,
                'pid_ki': 0.01,
                'pid_kd': 0.05
            })

        while not done:
            if controller_type == "Threshold+PID":
                action = controller.get_action(obs)
            else:
                action = np.random.uniform(-1, 1, 4)

            obs, reward, done, _ = env.step(action)

        metrics = env.get_metrics()
        history = env.history

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("SLO Miss Rate", f"{metrics['slo_miss_rate']:.2%}")
        with col2:
            st.metric("Energy (Wh)", f"{metrics['total_energy']:.1f}")
        with col3:
            st.metric("Max Temp (°C)", f"{metrics['max_temp']:.1f}")
        with col4:
            st.metric("Throttle Events", int(metrics['n_throttle_events']))

        st.subheader("System Dynamics")

        steps = [h['step'] for h in history]
        queue_lens = [h['queue_len'] for h in history]
        powers = [h['power'] for h in history]

        fig, axes = plt.subplots(3, 1, figsize=(12, 8))

        axes[0].plot(steps, queue_lens, 'b-', linewidth=2)
        axes[0].set_title("Queue Length", fontweight='bold')
        axes[0].set_ylabel("Jobs in Queue")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(steps, powers, 'r-', linewidth=2)
        axes[1].set_title("Power Consumption", fontweight='bold')
        axes[1].set_ylabel("Power (W)")
        axes[1].grid(True, alpha=0.3)

        temps = {}
        for h in history:
            for device, temp in h['temps'].items():
                if device not in temps:
                    temps[device] = []
                temps[device].append(temp)

        for device, temp_list in temps.items():
            axes[2].plot(steps, temp_list, label=device, linewidth=2)

        axes[2].axhline(y=85, color='red', linestyle='--', label='Thermal Limit')
        axes[2].set_title("Device Temperatures", fontweight='bold')
        axes[2].set_xlabel("Step")
        axes[2].set_ylabel("Temperature (°C)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        st.pyplot(fig)

st.sidebar.markdown("---")
st.sidebar.markdown("**Edge Thermal RL** v1.0")
