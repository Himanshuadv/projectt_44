"""
Core Edge Server Simulator with Gym-compatible API.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque
import logging
from typing import Tuple, Dict, Any, List

logger = logging.getLogger(__name__)


class EdgeThermalEnv(gym.Env):
    """
    Gym environment for joint autoscaling and DVFS control under thermal constraints.
    """

    metadata = {'render_modes': ['human']}

    def __init__(self, config: Dict[str, Any]):
        """Initialize environment."""
        self.config = config
        self.seed_val = config.get('seed', 42)
        self.rng = np.random.RandomState(self.seed_val)

        # Episode params
        self.episode_length = config.get('episode_length', 3600)
        self.dt = config.get('dt', 1.0)
        self.n_steps = int(self.episode_length / self.dt)

        # Import here to avoid circular dependencies
        from .workload import WorkloadGenerator
        from .thermal import ThermalModel
        from .slo import SLOTracker

        # Workload
        self.workload_gen = WorkloadGenerator(
            pattern=config.get('workload_type', 'poisson_low'),
            rng=self.rng,
            config=config
        )

        # Thermal
        self.thermal_model = ThermalModel(
            time_constant=config.get('thermal_time_constant', 300),
            ambient_temp=config.get('ambient_temp', 25.0),
            dt=self.dt,
            devices=list(config.get('device_configs', {}).keys()) or ['CPU', 'GPU', 'NPU']
        )

        # SLO tracking
        self.slo_tracker = SLOTracker()

        # Resource state
        self.n_replicas = config.get('n_replicas_init', 4)
        self.n_replicas_min = config.get('n_replicas_min', 1)
        self.n_replicas_max = config.get('n_replicas_max', 16)

        self.device_configs = config.get('device_configs', {
            'CPU': {'idle_power': 10, 'peak_power': 50},
            'GPU': {'idle_power': 15, 'peak_power': 100},
            'NPU': {'idle_power': 5, 'peak_power': 40}
        })

        self.dvfs_state = {dev: 1.0 for dev in self.device_configs.keys()}
        self.power_cap = config.get('power_cap', 500.0)

        # Queued jobs
        self.queue = deque()
        self.job_counter = 0

        # Metrics
        self.reward_weights = config.get('reward_weights', {
            'w1': 1.0, 'w2': 0.5, 'w3': 1.0, 'w4': 0.2
        })
        self.noise_std = config.get('noise_std', 0.01)

        # Logging
        self.history = []
        self.step_count = 0

        self._setup_spaces()

    def _setup_spaces(self):
        """Define action and observation spaces."""
        # Action: [replica_delta: {-1,0,+1}, dvfs_cpu, dvfs_gpu, dvfs_npu]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )

        # Observation
        n_devices = len(self.device_configs)
        obs_dim = 1 + n_devices + 1 + 1 + 1 + 1 + n_devices + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32
        )

    def reset(self, seed: int = None, options: Dict = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state (Gymnasium API)."""
        if seed is not None:
            self.seed_val = seed
            self.rng = np.random.RandomState(self.seed_val)

        self.queue.clear()
        self.n_replicas = self.config.get('n_replicas_init', 4)
        self.dvfs_state = {dev: 1.0 for dev in self.device_configs.keys()}
        self.thermal_model.reset()
        self.slo_tracker.reset()
        self.history.clear()
        self.step_count = 0
        self.job_counter = 0

        obs = self._get_observation()
        return obs, {}  # Gymnasium expects (obs, info_dict)

    def _get_observation(self) -> np.ndarray:
        """Construct current observation."""
        devices_sorted = sorted(self.device_configs.keys())
        temps = [self.thermal_model.get_temp(dev) for dev in devices_sorted]
        dvfs_vals = [self.dvfs_state[dev] for dev in devices_sorted]

        obs = np.array([
            len(self.queue), *temps, float(self.n_replicas),
            self.thermal_model.get_power(), self.thermal_model.ambient_temp,
            self.slo_tracker.get_recent_miss_rate(),
            *dvfs_vals, float(self.thermal_model.get_throttle_flag())
        ], dtype=np.float32)

        noise = self.rng.normal(0, self.noise_std, obs.shape)
        return obs + noise

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one environment step (Gymnasium API returns 5 values)."""
        truncated = False  # New Gymnasium parameter
        done = self.step_count >= self.n_steps

        # Parse action
        replica_delta = int(np.round(action[0]))
        new_dvfs = {dev: float(action[i+1])
                    for i, dev in enumerate(sorted(self.device_configs.keys()))}

        self._apply_autoscale(replica_delta)
        self.dvfs_state.update(new_dvfs)
        self._generate_arrivals()
        self._run_jobs()

        power_used = self._compute_power()
        power_per_device = {dev: power_used / len(self.device_configs)
                           for dev in self.device_configs.keys()}
        self.thermal_model.step(power_per_device)

        self._apply_throttling()
        reward = self._compute_reward()
        self._log_step(action, power_used, reward)

        self.step_count += 1
        obs = self._get_observation()

        # Gymnasium: return (obs, reward, terminated, truncated, info)
        return obs, reward, done, truncated, {'step': self.step_count}

    def _apply_autoscale(self, delta: int):
        """Adjust replica count."""
        new_count = self.n_replicas + delta
        self.n_replicas = int(np.clip(new_count, self.n_replicas_min, self.n_replicas_max))

    def _generate_arrivals(self):
        """Generate new job arrivals."""
        arrivals = self.workload_gen.generate_arrivals(time_step=self.step_count)
        for job in arrivals:
            job.job_id = self.job_counter
            self.job_counter += 1
            self.queue.append(job)

    def _run_jobs(self):
        """Process queued jobs."""
        replicas_available = self.n_replicas
        jobs_to_remove = []

        for i, job in enumerate(list(self.queue)):
            if replicas_available <= 0:
                break

            avg_dvfs = np.mean(list(self.dvfs_state.values()))
            progress = self.dt * avg_dvfs
            job.remaining_time -= progress
            job.time_in_system += self.dt

            if job.remaining_time <= 0:
                jobs_to_remove.append(i)
                self.slo_tracker.record_completion(job)

            replicas_available -= 1

        for i in sorted(jobs_to_remove, reverse=True):
            del list(self.queue)[i]

    def _compute_power(self) -> float:
        """Compute total system power."""
        power = 0.0
        for dev, config in self.device_configs.items():
            dvfs_level = self.dvfs_state.get(dev, 1.0)
            power += config.get('idle_power', 10) + config.get('peak_power', 50) * (dvfs_level ** 2)
        return min(power * self.n_replicas, self.power_cap)

    def _apply_throttling(self):
        """Apply throttling if temperature exceeds limit."""
        thermal_limit = self.config.get('thermal_limit', 85.0)
        for dev in self.device_configs.keys():
            if self.thermal_model.get_temp(dev) >= thermal_limit:
                self.thermal_model.set_throttle_flag(True)
                self.dvfs_state[dev] = max(0.5, self.dvfs_state[dev] - 0.1)

    def _compute_reward(self) -> float:
        """Compute composite reward."""
        w1 = self.reward_weights.get('w1', 1.0)
        w2 = self.reward_weights.get('w2', 0.5)
        w3 = self.reward_weights.get('w3', 1.0)
        w4 = self.reward_weights.get('w4', 0.2)

        slo_miss = self.slo_tracker.get_recent_miss_rate()
        energy = self._compute_power() * self.dt / 3600.0
        throttle_events = float(self.thermal_model.get_throttle_flag())
        avg_latency = self.slo_tracker.get_avg_latency()

        reward = -(w1 * slo_miss / 0.05 + w2 * energy / 100.0 +
                   w3 * throttle_events + w4 * avg_latency / 50.0)
        return reward

    def _log_step(self, action: np.ndarray, power: float, reward: float):
        """Log step data."""
        devices_sorted = sorted(self.device_configs.keys())
        self.history.append({
            'step': self.step_count,
            'queue_len': len(self.queue),
            'n_replicas': self.n_replicas,
            'power': power,
            'reward': reward,
            'temps': {dev: self.thermal_model.get_temp(dev) for dev in devices_sorted},
            'dvfs': dict(self.dvfs_state),
            'action': action.tolist()
        })

    def get_metrics(self) -> Dict[str, float]:
        """Retrieve episode metrics."""
        return {
            'slo_miss_rate': self.slo_tracker.get_miss_rate(),
            'avg_latency': self.slo_tracker.get_avg_latency(),
            'max_temp': max(self.thermal_model.get_temp(d)
                           for d in self.thermal_model.devices),
            'n_throttle_events': self.thermal_model.n_throttle_events,
            'total_energy': sum(h['power'] * self.dt / 3600.0 for h in self.history)
        }

    def render(self, mode='human'):
        """Render environment state."""
        if self.step_count % 100 == 0:
            print(f"Step {self.step_count}: Queue={len(self.queue)}, "
                  f"Replicas={self.n_replicas}, Power={self._compute_power():.1f}W")

    def close(self):
        """Clean up."""
        pass
