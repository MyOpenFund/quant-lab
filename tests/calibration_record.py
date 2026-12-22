"""``record(name, value, **context)``: a calibration rate, printed, and appended as one JSON line to the file named
by QUANT_LAB_CALIBRATION_RECORD when it is set (the rates then go into the progress ledger by hand)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime


def record(name: str, value: float, **context) -> dict:
    line = {"name": name, "value": value, "at": datetime.now(UTC).isoformat(), **context}
    print(f"\n[calibration] {json.dumps(line, sort_keys=True)}")
    path = os.environ.get("QUANT_LAB_CALIBRATION_RECORD")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")
    return line
