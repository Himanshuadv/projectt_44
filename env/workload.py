"""
Workload generation and job modeling.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Job:
    """Represents a single job/task."""
    job_id: int = 0
    arrival_time: float = 0.0
    deadline: float = 0.0
    service_time: float = 0.0
    remaining_time: float = field(init=False)
    time_in_system: float = 0.0
    job_type: str = 'mid'
    resource_mix: Dict[str, float] = field(default_factory=lambda: {'CPU': 1.0, 'GPU': 0.0, 'NPU': 0.0})

    def __post_init__(self):
        self.remaining_time = self.service_time


class WorkloadGenerator:
    """Generates synthetic workloads."""

    def __init__(self, pattern: str, rng: np.random.RandomState, config: Dict[str, Any]):
        self.pattern = pattern
        self.rng = rng
        self.config = config

        self.lambda_low = config.get('lambda_low', 0.5)
        self.lambda_high = config.get('lambda_high', 2.0)
        self.service_light = config.get('service_light', 10.0)
        self.service_mid = config.get('service_mid', 30.0)
        self.service_heavy = config.get('service_heavy', 60.0)
        self.slo = config.get('slo', 120.0)

        self.job_dist = config.get('job_dist', {'light': 0.3, 'mid': 0.5, 'heavy': 0.2})
        self.resource_mixes = config.get('resource_mixes', {
            'light': {'CPU': 1.0, 'GPU': 0.0, 'NPU': 0.0},
            'mid': {'CPU': 0.6, 'GPU': 0.3, 'NPU': 0.1},
            'heavy': {'CPU': 0.2, 'GPU': 0.6, 'NPU': 0.2}
        })

    def generate_arrivals(self, time_step: int) -> List[Job]:
        """Generate job arrivals for this time step."""
        current_time = time_step * self.config.get('dt', 1.0)
        dt = self.config.get('dt', 1.0)
        arrivals = []

        if self.pattern == 'poisson_low':
            n_arrivals = self.rng.poisson(self.lambda_low * dt)
        elif self.pattern == 'poisson_high':
            n_arrivals = self.rng.poisson(self.lambda_high * dt)
        elif self.pattern == 'bursty':
            on_duration = self.config.get('on_duration', 300)
            off_duration = self.config.get('off_duration', 300)
            cycle_time = current_time % (on_duration + off_duration)
            is_on = cycle_time < on_duration
            n_arrivals = self.rng.poisson(self.lambda_high * dt) if is_on else 0
        else:  # trace
            period = self.config.get('period', 3600)
            base_lambda = (self.lambda_low + self.lambda_high) / 2
            modulation = (self.lambda_high - self.lambda_low) / 2
            lambda_t = base_lambda + modulation * np.sin(2 * np.pi * current_time / period)
            n_arrivals = self.rng.poisson(lambda_t * dt)

        for _ in range(n_arrivals):
            job_type = self.rng.choice(list(self.job_dist.keys()),
                                      p=list(self.job_dist.values()))

            if job_type == 'light':
                service_time = self.rng.exponential(self.service_light)
            elif job_type == 'mid':
                service_time = self.rng.exponential(self.service_mid)
            else:
                service_time = self.rng.exponential(self.service_heavy)

            job = Job(
                arrival_time=current_time,
                deadline=current_time + self.slo,
                service_time=service_time,
                job_type=job_type,
                resource_mix=self.resource_mixes.get(job_type, {})
            )
            arrivals.append(job)

        return arrivals
