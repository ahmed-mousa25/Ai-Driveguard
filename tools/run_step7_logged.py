"""Runs step7_drive_guard.main() unchanged, but prints the phone probability once per second.
Does NOT modify step7_drive_guard.py: it only wraps PhoneDetector.update at runtime."""
import os
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the DriveGuard folder
sys.path.insert(0, PROJECT)
import step7_drive_guard as s7  # noqa: E402

_orig_update = s7.PhoneDetector.update
_last = {"t": None, "max_raw": 0.0}


def logged_update(self, prob, t):
    state = _orig_update(self, prob, t)
    _last["max_raw"] = max(_last["max_raw"], prob)
    if _last["t"] is None:
        _last["t"] = t
    if t - _last["t"] >= 1.0:
        print(f"PROB t={t:.1f} avg={self.avg_prob:.2f} max_raw_1s={_last['max_raw']:.2f} "
              f"sec={self.seconds(t):.1f} {state}", flush=True)
        _last["t"], _last["max_raw"] = t, 0.0
    return state


s7.PhoneDetector.update = logged_update
sys.argv = ["step7_drive_guard.py"] + sys.argv[1:]
s7.main()
