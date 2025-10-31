"""
SLO tracking: latency and deadline adherence.
"""

import numpy as np
from typing import List


class SLOTracker:
    """Tracks job completion times and SLO violations."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.completed_jobs = []
        self.recent_latencies = []
        self.recent_misses = []

    def record_completion(self, job):
        """Record a completed job."""
        self.completed_jobs.append(job)
        latency = job.time_in_system
        miss = 1.0 if latency > (job.deadline - job.arrival_time) else 0.0

        self.recent_latencies.append(latency)
        self.recent_misses.append(miss)

        if len(self.recent_latencies) > self.window_size:
            self.recent_latencies.pop(0)
            self.recent_misses.pop(0)

    def get_miss_rate(self) -> float:
        if len(self.completed_jobs) == 0:
            return 0.0
        misses = sum(1 for job in self.completed_jobs
                     if job.time_in_system > (job.deadline - job.arrival_time))
        return misses / len(self.completed_jobs)

    def get_recent_miss_rate(self) -> float:
        if len(self.recent_misses) == 0:
            return 0.0
        return np.mean(self.recent_misses)

    def get_avg_latency(self) -> float:
        if len(self.recent_latencies) == 0:
            return 0.0
        return np.mean(self.recent_latencies)

    def reset(self):
        self.completed_jobs.clear()
        self.recent_latencies.clear()
        self.recent_misses.clear()
