"""Runs step7_drive_guard.main() unchanged (with --no-phone) and prints, once per second:
EAR avg/min, MAR max, smile (mouth width / face width) and face width (% of the frame).
Does NOT modify any project file: it only wraps two functions at runtime."""
import os
import sys
import time

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the DriveGuard folder
sys.path.insert(0, PROJECT)
import step7_drive_guard as s7  # noqa: E402

s6 = s7.s6
acc = {"ear": [], "mar": [], "smile": [], "facew": [], "t0": None, "start": None}

_orig_face_box = s6.face_box


def face_box_wrapped(points, w, h, *args, **kwargs):
    pts = np.asarray(points)
    if len(pts) > 454:
        face_w = np.linalg.norm(pts[454] - pts[234])        # cheek to cheek
        if face_w > 0:
            acc["smile"].append(np.linalg.norm(pts[291] - pts[61]) / face_w)   # mouth corners
            acc["facew"].append(face_w / w)
    return _orig_face_box(points, w, h, *args, **kwargs)


s6.face_box = face_box_wrapped

_orig_update = s6.DrowsinessDetector.update


def update_wrapped(self, ear, mar, pitch, t, *args, **kwargs):
    state = _orig_update(self, ear, mar, pitch, t, *args, **kwargs)
    acc["ear"].append(ear)
    acc["mar"].append(mar)
    if acc["t0"] is None:
        acc["t0"] = acc["start"] = t
    if t - acc["t0"] >= 1.0:
        e = acc["ear"]
        sm = acc["smile"] or [0]
        fw = acc["facew"] or [0]
        print(f"M t={t - acc['start']:5.1f} ear_avg={np.mean(e):.3f} ear_min={min(e):.3f} "
              f"mar_max={max(acc['mar']):.2f} smile={np.mean(sm):.3f} face_w={np.mean(fw):.0%} "
              f"thr={self.ear_threshold:.3f} {state}", flush=True)
        acc.update(ear=[], mar=[], smile=[], facew=[], t0=t)
    return state


s6.DrowsinessDetector.update = update_wrapped
sys.argv = ["step7_drive_guard.py", "--no-phone"] + sys.argv[1:]
s7.main()
