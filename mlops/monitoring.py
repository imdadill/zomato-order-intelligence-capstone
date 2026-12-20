"""In-process monitoring metrics (Part E task 4): a counter, a gauge and a latency distribution."""
from collections import deque

import numpy as np


class Monitor:
    def __init__(self, window=100):
        self.total_predictions = 0            # counter
        self.total_errors = 0                 # counter
        self._flags = deque(maxlen=window)    # gauge source: last `window` cancel-risk flags
        self._latencies = []                  # latency distribution (milliseconds)

    def record(self, latency_ms, error=False, flag=None):
        self.total_predictions += 1
        if error:
            self.total_errors += 1
        if flag is not None:
            self._flags.append(int(flag))
        self._latencies.append(float(latency_ms))

    @property
    def flagged_share_last_100(self):         # gauge
        return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self):
        if not self._latencies:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        a = np.asarray(self._latencies)
        return {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share_last_100, **self.latency_percentiles()}
