"""
Classical baseline controllers.
"""

import numpy as np
from typing import Dict, Any


class ThresholdAutoscaler:
    """Simple threshold-based autoscaler."""

    def __init__(self, queue_high: int = 10, queue_low: int = 3, dvfs_fixed: float = 1.0):
        self.queue_high = queue_high
        self.queue_low = queue_low
        self.dvfs_fixed = dvfs_fixed

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        queue_len = obs[0]

        if queue_len > self.queue_high:
            replica_action = 1.0
        elif queue_len < self.queue_low:
            replica_action = -1.0
        else:
            replica_action = 0.0

        n_dvfs = 3
        dvfs_actions = [self.dvfs_fixed] * n_dvfs

        action = np.concatenate([[replica_action], dvfs_actions]).astype(np.float32)
        return action


class PIDController:
    """PID controller for frequency scaling."""

    def __init__(self, Kp: float = 0.1, Ki: float = 0.01, Kd: float = 0.05, setpoint: float = 70.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint

        self.integral = 0.0
        self.last_error = 0.0

    def compute(self, measurement: float, dt: float = 1.0) -> float:
        error = self.setpoint - measurement
        self.integral += error * dt
        derivative = (error - self.last_error) / dt
        self.last_error = error

        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        return np.clip(output, -1.0, 1.0)

    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0


class HybridPIDController:
    """Combines threshold autoscaler with PID DVFS control."""

    def __init__(self, config: Dict[str, Any]):
        self.autoscaler = ThresholdAutoscaler(
            queue_high=config.get('queue_high', 10),
            queue_low=config.get('queue_low', 3)
        )
        self.pid_temp = PIDController(
            Kp=config.get('pid_kp', 0.1),
            Ki=config.get('pid_ki', 0.01),
            Kd=config.get('pid_kd', 0.05),
            setpoint=config.get('temp_setpoint', 70.0)
        )

    def get_action(self, obs: np.ndarray, dt: float = 1.0) -> np.ndarray:
        queue_len = obs[0]
        temps = obs[1:4]

        replica_action = 1.0 if queue_len > self.autoscaler.queue_high else (
            -1.0 if queue_len < self.autoscaler.queue_low else 0.0
        )

        max_temp = np.max(temps)
        pid_output = self.pid_temp.compute(max_temp, dt)

        base_dvfs = 0.8
        dvfs_actions = [np.clip(base_dvfs + pid_output * 0.2, 0.5, 1.0) for _ in range(3)]

        action = np.concatenate([[replica_action], dvfs_actions]).astype(np.float32)
        return action
