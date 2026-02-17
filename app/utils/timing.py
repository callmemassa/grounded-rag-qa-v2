from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Timer:
    start: float

    @classmethod
    def start_new(cls) -> "Timer":
        return cls(start=time.perf_counter())

    def ms(self) -> int:
        return int((time.perf_counter() - self.start) * 1000)


class Stopwatch:

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._last = self._t0
        self.marks: dict[str, int] = {}

    def mark(self, name: str) -> int:
        now = time.perf_counter()
        ms = int((now - self._last) * 1000)
        self.marks[name] = ms
        self._last = now
        return ms

    def total_ms(self) -> int:
        return int((time.perf_counter() - self._t0) * 1000)