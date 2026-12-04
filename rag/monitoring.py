"""Lightweight in-process monitoring for the RAG service.

Tracks request volume, latency percentiles (retrieval and end-to-end),
how often the model refuses ("not in the documents") and LLM error rate.
"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np


class Monitor:
    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self.retrieval_ms: deque[float] = deque(maxlen=window)
        self.total_ms: deque[float] = deque(maxlen=window)
        self.requests = self.refusals = self.errors = 0

    def record(self, retrieval_ms: float, total_ms: float, refused: bool, error: bool) -> None:
        with self._lock:
            self.requests += 1
            self.refusals += refused
            self.errors += error
            self.retrieval_ms.append(retrieval_ms)
            self.total_ms.append(total_ms)

    @staticmethod
    def _pcts(values) -> dict:
        if not values:
            return {"p50": None, "p95": None}
        arr = np.asarray(values)
        return {"p50": round(float(np.percentile(arr, 50)), 1), "p95": round(float(np.percentile(arr, 95)), 1)}

    def snapshot(self) -> dict:
        with self._lock:
            n = max(self.requests, 1)
            return {
                "requests": self.requests,
                "retrieval_latency_ms": self._pcts(self.retrieval_ms),
                "total_latency_ms": self._pcts(self.total_ms),
                "refusal_rate": round(self.refusals / n, 3),
                "error_rate": round(self.errors / n, 3),
            }
