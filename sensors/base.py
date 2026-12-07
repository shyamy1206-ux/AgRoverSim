"""Sampling rate scheduler and FIFO latency buffer for sensor models."""

from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class RateScheduler:
    """Triggers sensor sampling at a target frequency [Hz] from the 1 kHz / 200 Hz plant loop."""

    def __init__(self, rate_hz: float) -> None:
        self.period_s = 1.0 / max(0.1, float(rate_hz))
        self.next_sample_t = 0.0

    def ready(self, t_s: float) -> bool:
        """Return True if a new sample should be generated at time t_s."""
        if t_s + 1e-9 >= self.next_sample_t:
            self.next_sample_t += self.period_s
            return True
        return False


class LatencyQueue(Generic[T]):
    """Delivers timestamped measurements after a specified processing/comms latency [s]."""

    def __init__(self, latency_s: float = 0.0) -> None:
        self.latency_s = max(0.0, float(latency_s))
        self._queue: deque[tuple[float, T]] = deque()

    def push(self, t_s: float, payload: T) -> None:
        """Enqueue a measurement captured at t_s, deliverable at t_s + latency_s."""
        self._queue.append((t_s + self.latency_s, payload))

    def pop_ready(self, t_s: float) -> T | None:
        """Return the latest measurement whose delivery time <= t_s, if any."""
        latest: T | None = None
        while self._queue and self._queue[0][0] <= t_s + 1e-9:
            _, latest = self._queue.popleft()
        return latest
