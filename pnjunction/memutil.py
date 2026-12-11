"""Process memory tracking and budget enforcement."""
from __future__ import annotations

import os
import resource


class MemoryBudgetExceeded(RuntimeError):
    """Raised when the process exceeds its RSS budget."""


def peak_rss_bytes() -> int:
    """Peak resident set size of this process [bytes] (Linux: ru_maxrss is KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def current_rss_bytes() -> int:
    """Current resident set size [bytes] via /proc (falls back to peak)."""
    try:
        with open("/proc/self/status", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return peak_rss_bytes()


class MemoryGuard:
    """Enforces a per-process RSS budget; check() raises when exceeded.

    The wafer-line constraint is 1.1 GiB per solver process; the guard is
    consulted inside Newton loops so a runaway device fails that device
    instead of the whole batch.
    """

    def __init__(self, budget_bytes: int | None):
        self.budget_bytes = budget_bytes
        self._page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

    def check(self) -> None:
        if self.budget_bytes is None:
            return
        if current_rss_bytes() > self.budget_bytes:
            raise MemoryBudgetExceeded(
                f"process RSS {current_rss_bytes() / 2**30:.3f} GiB exceeds "
                f"budget {self.budget_bytes / 2**30:.3f} GiB"
            )

    def headroom_bytes(self) -> float:
        if self.budget_bytes is None:
            return float("inf")
        return self.budget_bytes - current_rss_bytes()
