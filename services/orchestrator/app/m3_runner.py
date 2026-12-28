"""Module 3 on one live hour: choose System 1 or System 2 and emit its plan.

Run as its own process (the orchestrator pipes in Module 1's step, Module 2's output and the
previous hour's Module 3 output). Nothing of Module 3's logic is here: this calls
``module3.serve.live.decide``. ``METACORE_M3_CKPT`` overrides the deployed gate.

    python app/m3_runner.py < {"m1": ..., "m2": ..., "previous": ...}
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

M3_SRC = Path(__file__).resolve().parents[2] / "learned" / "module3_metapolicy" / "src"


def main() -> int:
    sys.path.insert(0, str(M3_SRC))
    try:
        from module3.serve.live import decide
    except Exception as exc:  # noqa: BLE001 -- e.g. torch or gymnasium not installed
        print(f"Module 3 could not be imported: {exc}", file=sys.stderr)
        return 2
    payload = json.load(sys.stdin)
    try:
        out = decide(
            payload["m1"],
            payload["m2"],
            payload.get("previous"),
            ckpt=os.environ.get("METACORE_M3_CKPT") or None,
        )
    except Exception as exc:  # noqa: BLE001 -- no gate file, or no Module 2 output
        print(f"Module 3 could not decide: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
