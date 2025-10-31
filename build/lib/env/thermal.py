"""
Thermal model: RC-ladder network for device temperature.
"""

import numpy as np
from typing import Dict, List


class ThermalModel:
    """Thermal dynamics via first-order RC model."""

    def __init__(self, time_constant: float, ambient_temp: float, dt: float, devices: List[str]):
        self.time_constant = time_constant
        self.ambient_temp = ambient_temp
        self.dt = dt
        self.devices = devices

        self.temps = {dev: ambient_temp for dev in devices}
        self.powers = {dev: 0.0 for dev in devices}
        self.throttle_flags = {dev: False for dev in devices}

        self.thermal_limit = 85.0
        self.n_throttle_events = 0

        self.R = {dev: 1.0 for dev in devices}
        self.C = {dev: time_constant for dev in devices}

    def step(self, power_by_device: Dict[str, float] = None):
        """Update thermal state."""
        if power_by_device is None:
            power_by_device = {}

        for dev in self.devices:
            P = power_by_device.get(dev, 0.0)
            self.powers[dev] = P

            dT_dt = (P - (self.temps[dev] - self.ambient_temp) / self.R[dev]) / self.C[dev]
            self.temps[dev] += dT_dt * self.dt

            if self.temps[dev] >= self.thermal_limit:
                self.throttle_flags[dev] = True
                self.n_throttle_events += 1
            else:
                self.throttle_flags[dev] = False

    def get_temp(self, device: str) -> float:
        return self.temps.get(device, self.ambient_temp)

    def get_power(self) -> float:
        return sum(self.powers.values())

    def get_throttle_flag(self) -> bool:
        return any(self.throttle_flags.values())

    def set_throttle_flag(self, flag: bool):
        for dev in self.devices:
            self.throttle_flags[dev] = flag

    def reset(self):
        self.temps = {dev: self.ambient_temp for dev in self.devices}
        self.powers = {dev: 0.0 for dev in self.devices}
        self.throttle_flags = {dev: False for dev in self.devices}
        self.n_throttle_events = 0
