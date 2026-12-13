"""Offline screening of recorded telemetry. No serial, networking or actuation."""
import json
import re
import sys
from dataclasses import dataclass


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def uint(n, limit):
    return type(n) is int and 0 <= n <= limit


@dataclass(frozen=True)
class Tank:
    empty_mm: int
    spill_mm: int

    def __post_init__(self):
        if not (uint(self.empty_mm, 4000) and uint(self.spill_mm, 4000)
                and 50 <= self.spill_mm < self.empty_mm):
            raise ValueError("invalid tank geometry")

    def depth_fraction(self, distance):
        if not uint(distance, self.empty_mm) or distance < self.spill_mm:
            raise ValueError("invalid range or overflow")
        return (self.empty_mm - distance) / (self.empty_mm - self.spill_mm)


class Shadow:
    """One instance per recording. Reject the rest of a session after a fault."""
    def __init__(self, tanks):
        self.tanks = tuple(tanks)
        if len(self.tanks) != 4:
            raise ValueError("four tank calibrations required")
        self.last = None
        self.release = (False,) * 4
        self.latched = False

    def inspect(self, line):
        if self.latched:
            return {"mode": "OFFLINE", "fault": "latched"}
        try:
            return self._inspect(line)
        except (ValueError, TypeError, RecursionError) as exc:
            self.latched = True
            return {"mode": "OFFLINE", "fault": str(exc)}

    def _inspect(self, line):
        if not isinstance(line, bytes) or len(line) > 384 or not line.endswith(b"\n"):
            raise ValueError("invalid frame length or terminator")
        frame = json.loads(line.decode("ascii"), object_pairs_hook=unique)
        fields = {"v", "boot", "seq", "ms", "age_ms", "mm", "sump_ok", "faults"}
        if type(frame) is not dict or set(frame) != fields:
            raise ValueError("schema")
        if not uint(frame["v"], 1) or frame["v"] != 1:
            raise ValueError("version")
        boot, seq, ms = frame["boot"], frame["seq"], frame["ms"]
        if not isinstance(boot, str) or not re.fullmatch("[0-9a-f]{16}", boot):
            raise ValueError("boot identifier")
        if not all(uint(n, 2**32-1) for n in (seq, ms)):
            raise ValueError("invalid counter")
        if self.last is not None:
            prior, count, tick = self.last
            if boot != prior or seq != count + 1 or not 0 < ms-tick <= 750:
                raise ValueError("restart, sequence loss or timing gap")
        if frame["sump_ok"] is not True or not uint(frame["faults"], 0):
            raise ValueError("sump or local fault")
        age, mm = frame["age_ms"], frame["mm"]
        if not all(type(x) is list and len(x) == 4 for x in (age, mm)):
            raise ValueError("four-channel vectors required")
        if not all(uint(n, min(500, ms)) for n in age):
            raise ValueError("stale sample")
        h = tuple(t.depth_fraction(d) for t, d in zip(self.tanks, mm))
        if max(h) >= .90:
            raise ValueError("high-high")
        # Depth only, illustrative thresholds. A high receiver vetoes its inlet.
        # D also needs a verified discharge budget before any physical use.
        self.release = tuple(
            (level >= .65 or (was and level > .50))
            and (i == 3 or h[i+1] < .75)
            for i, (level, was) in enumerate(zip(h, self.release))
        )
        self.last = boot, seq, ms
        return {"mode": "OFFLINE", "seq": seq, "depth_fraction": h,
                "release_demand_only": self.release, "fault": None}


def main():
    if sys.argv[1:] != ["--example"]:
        raise SystemExit("Use --example for synthetic geometry only")
    shadow = Shadow([Tank(200, 80)] * 4)
    while line := sys.stdin.buffer.readline(385):
        result = shadow.inspect(line)
        print(json.dumps(result, allow_nan=False))
        if result["fault"]:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
