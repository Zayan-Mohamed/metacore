"""Module 4's storm level for the hours it is given, one {"level", "storm"} per hour.

Its own process because importing Module 4 loads OpenDSS, which never shares a process with a
learned model (ADR 0003). Module 4 is only read.

    python app/storm_runner.py < meteorology.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

M4_SRC = Path(__file__).resolve().parents[3] / "deterministic-core" / "module4_verification" / "src"


def main() -> int:
    sys.path.insert(0, str(M4_SRC))
    from verification.risk.calibration import Calibration
    from verification.risk.situation import HAZARD_LEVELS, hazard_bucket

    cal = Calibration.load()
    hours = []
    for met in json.load(sys.stdin)["meteorology"]:
        level = cal.hazard_level_at([met["wind_50m_ms"][i] for i in cal.islands],
                                    [met["precip_mm_hr"][i] for i in cal.islands])
        hours.append({"level": HAZARD_LEVELS[level], "storm": hazard_bucket(level) == "STORM"})
    print(json.dumps({"hours": hours}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
