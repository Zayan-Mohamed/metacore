"""Priority tier of every feeder group: F1 (critical, assumed) is tier 1, F2 is tier 3."""

from __future__ import annotations

from module3.twin.topology import PRIORITY_TIER

PRIORITY = dict(PRIORITY_TIER)
CRITICAL_NODES = {n for n, t in PRIORITY.items() if t == 1}
