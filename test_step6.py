"""
Tests for step6_full_drowsiness.py with FAKE inputs (no camera, no MediaPipe).
Run: python test_step6.py
"""

import numpy as np
import cv2

import step6_full_drowsiness as d

FPS = 30
DT = 1.0 / FPS
OPEN_EAR, CLOSED_EAR = 0.30, 0.10


def calibrated_detector(t0=0.0):
    """Detector after 5 s of normal driving (eyes open, head straight)."""
    det = d.DrowsinessDetector()
    t = t0
    while det.state == d.CALIBRATING:
        det.update(OPEN_EAR, 0.05, 0.0, t)
        t += DT
    return det, t


def run(det, t, seconds, ear=OPEN_EAR, mar=0.05, pitch=0.0, roll=0.0):
    """Feed the same values for `seconds`. Returns (new time, list of states seen)."""
    states = []
    for _ in range(int(round(seconds * FPS))):
        states.append(det.update(ear, mar, pitch, t, roll))
        t += DT
    return t, states


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    assert cond, name


# ---------------------------------------------------------------------------
def test_calibration():
    det, _ = calibrated_detector()
    check("calibration: threshold = 0.75 x normal EAR (0.30 -> 0.225)",
          abs(det.ear_threshold - 0.225) < 1e-6)

    # A driver with small eyes (normal EAR 0.20): old fixed 0.21 would say "closed" forever
    det = d.DrowsinessDetector()
    t = 0.0
    while det.state == d.CALIBRATING:
        det.update(0.20, 0.05, 0.0, t)
        t += DT
    t, states = run(det, t, 3.0, ear=0.20)
    check("calibration: small-eyed driver is not flagged", set(states) == {d.ALERT})


def test_blink_is_ignored():
    det, t = calibrated_detector()
    seen = []
    for _ in range(10):  # 10 normal blinks of 0.15 s
        t, s1 = run(det, t, 0.15, ear=CLOSED_EAR)
        t, s2 = run(det, t, 2.0)
        seen += s1 + s2
    check("blinks: normal blinking stays ALERT", set(seen) == {d.ALERT})


def test_eye_closure_seconds_and_latency():
    det, t = calibrated_detector()
    start = t
    t, states = run(det, t, 1.5, ear=CLOSED_EAR)
    check("eyes closed 1.5 s -> WARNING, no beep", states[-1] == d.WARNING and not det.should_beep())
    t, states = run(det, t, 0.6, ear=CLOSED_EAR)
    first_drowsy = start + (1.5 * FPS + states.index(d.DROWSY)) * DT
    check(f"eyes closed 2.0 s -> DROWSY + beep (at {first_drowsy - start:.2f}s)",
          d.DROWSY in states and abs(first_drowsy - start - 2.0) <= DT + 1e-9)
    check(f"alarm latency {det.alarm_latencies[-1] * 1000:.0f} ms < 2000 ms",
          det.alarm_latencies[-1] < 2.0)
    t, states = run(det, t, 1.5, ear=CLOSED_EAR)
    check("eyes closed 3.6 s -> CRITICAL", states[-1] == d.CRITICAL)
    t, _ = run(det, t, 1.0)
    check("eye closure saved as EYE_CLOSURE event with duration",
          det.events and det.events[-1]["type"] == "EYE_CLOSURE"
          and abs(det.events[-1]["duration_sec"] - 3.6) < 0.1)


def test_same_result_at_15_fps():
    global FPS, DT
    FPS, DT = 15, 1.0 / 15
    try:
        det, t = calibrated_detector()
        t, states = run(det, t, 2.1, ear=CLOSED_EAR)
        check("15 FPS: still DROWSY after ~2 s (seconds, not frames)", states[-1] == d.DROWSY)
    finally:
        FPS, DT = 30, 1.0 / 30


def test_flicker_does_not_reset():
    det, t = calibrated_detector()
    t, _ = run(det, t, 1.5, ear=CLOSED_EAR)
    t, _ = run(det, t, 0.1, ear=OPEN_EAR)       # eyes flicker open for 0.1 s
    t, states = run(det, t, 0.6, ear=CLOSED_EAR)
    check("flicker: 1.5 s + 0.1 s open + 0.6 s still counts as one 2.2 s closure -> DROWSY",
          states[-1] == d.DROWSY)

    det, t = calibrated_detector()
    t, _ = run(det, t, 1.8, ear=CLOSED_EAR)     # closed 1.8 s (under 2 s), then OPEN
    t, states = run(det, t, 1.0)
    check("closed 1.8 s then open -> NO alarm while the eyes are open (count frozen in the gap)",
          d.DROWSY not in states and not det.alarm_latencies)
    det, t = calibrated_detector()
    t, _ = run(det, t, 3.8, pitch=+30.0)        # same for the head: 3.8 s down...
    t, states = run(det, t, 1.0)                # ...then up: no CRITICAL at "4 s"
    check("head down 3.8 s then up -> no CRITICAL while the head is already up",
          d.CRITICAL not in states)

    det, t = calibrated_detector()
    t, _ = run(det, t, 1.5, ear=CLOSED_EAR)
    t, _ = run(det, t, 1.0, ear=OPEN_EAR)       # really opened eyes for 1 s
    t, states = run(det, t, 0.6, ear=CLOSED_EAR)
    check("real opening (1 s) does reset the timer", states[-1] == d.ALERT)


def test_perclos():
    det, t = calibrated_detector()
    # 1.2 s closed + 1.8 s open, again and again = 40% closed, but never 2 s in a row
    states = []
    for _ in range(20):  # 60 s
        t, s1 = run(det, t, 1.2, ear=CLOSED_EAR)
        t, s2 = run(det, t, 1.8)
        states += s1 + s2
    check(f"PERCLOS: {det.perclos:.0%} closed with no long closure -> DROWSY",
          det.state == d.DROWSY and "PERCLOS" in det.reason)
    check("PERCLOS: waits for 30 s of history before deciding",
          d.DROWSY not in states[:int(25 * FPS)])


def test_yawn():
    det, t = calibrated_detector()
    t, states = run(det, t, 0.6, mar=0.8)
    t, _ = run(det, t, 2.0)
    check("talking / short mouth opening (0.6 s) is not a yawn", len(det.yawn_times) == 0)
    t, states = run(det, t, 1.1, mar=0.8)
    check("one yawn shows WARNING right away (after 1 s)", states[-1] == d.WARNING and det.reason == "yawn")
    t, states = run(det, t, 3.5)
    check("single yawn WARNING clears after 3 s", states[-1] == d.ALERT)
    t, _ = run(det, t, 20.0)
    for _ in range(3):
        t, _ = run(det, t, 2.5, mar=0.8)
        t, _ = run(det, t, 20.0)
    check("3+ yawns in 5 min -> WARNING stays on",
          det.state == d.WARNING and "yawns in 5 min" in det.reason)
    check("yawns saved as YAWN events", sum(e["type"] == "YAWN" for e in det.events) == 4)
    t, _ = run(det, t, 301.0)
    check("yawns older than 5 min are forgotten", det.state == d.ALERT)


def test_head_direction():
    det, t = calibrated_detector()
    t, states = run(det, t, 3.0, pitch=+30.0)
    check("head DOWN 30 deg for 3 s -> DROWSY", states[-1] == d.DROWSY)
    det, t = calibrated_detector()
    t, states = run(det, t, 3.0, pitch=-30.0)
    check("head BACK 30 deg for 3 s -> DROWSY", states[-1] == d.DROWSY and "back" in det.reason)
    det, t = calibrated_detector()
    t, states = run(det, t, 3.0, roll=35.0)
    check("head on the SIDE (roll 35) for 3 s -> DROWSY", states[-1] == d.DROWSY and "side" in det.reason)
    det, t = calibrated_detector()
    t, states = run(det, t, 3.0, roll=-35.0)
    check("head on the OTHER side (roll -35) -> DROWSY", states[-1] == d.DROWSY)
    det, t = calibrated_detector()
    t, states = run(det, t, 5.0, pitch=-10.0, roll=15.0)
    check("small normal head movement (10 up, 15 side) -> stays ALERT", set(states) == {d.ALERT})


def test_face_lost():
    det, t = calibrated_detector()
    t, _ = run(det, t, 1.5, ear=CLOSED_EAR)
    for _ in range(3):                           # MediaPipe misses 3 frames (0.1 s)
        det.face_lost(t)
        t += DT
    t, states = run(det, t, 0.6, ear=CLOSED_EAR)
    check("face lost for 3 frames does NOT reset a long eye closure -> DROWSY",
          states[-1] == d.DROWSY)

    # Normal driving, then the face disappears (looking over the shoulder)
    det, t = calibrated_detector()
    t, _ = run(det, t, 1.0)
    states = []
    for _ in range(int(6.0 * FPS)):              # face gone for 6 s
        states.append(det.face_lost(t))
        t += DT
    check("normal driving, face gone 1.9 s -> still ALERT", states[int(1.9 * FPS)] == d.ALERT)
    check("normal driving, face gone 2.5 s -> WARNING 'no face', no beep",
          states[int(2.5 * FPS)] == d.WARNING)
    check("normal driving, face gone 5 s+ -> DROWSY + beep",
          states[-1] == d.DROWSY and det.should_beep() and "no face" in det.reason)
    t, states = run(det, t, 0.5)
    check("face back with eyes open -> ALERT", states[-1] == d.ALERT)


def test_head_falls_out_of_view():
    # Head goes down for 1 s, then the face leaves the camera (head fell forward)
    det, t = calibrated_detector()
    t, _ = run(det, t, 1.0, pitch=+30.0)
    states = []
    for _ in range(int(3.5 * FPS)):
        states.append(det.face_lost(t))
        t += DT
    check("head down, then face out of view -> DROWSY + beep at 2.5 s (alarm does NOT disappear)",
          states[int(1.6 * FPS)] == d.DROWSY and det.should_beep())
    check("head out of view -> CRITICAL at 4 s", states[-1] == d.CRITICAL
          and "head down" in det.reason and "out of view" in det.reason)
    t, _ = run(det, t, 1.0)                      # face back, head straight
    check("head nod saved as one HEAD_NOD event (down) including the out-of-view time",
          det.events[-1]["type"] == "HEAD_NOD" and det.events[-1]["direction"] == "down"
          and det.events[-1]["duration_sec"] >= 4.4)

    # Eyes closed 2.5 s, then the face disappears -> the closure keeps counting
    det, t = calibrated_detector()
    t, _ = run(det, t, 2.5, ear=CLOSED_EAR)
    for _ in range(int(1.5 * FPS)):
        state = det.face_lost(t)
        t += DT
    check("eyes closed, then face out of view -> CRITICAL at 3.5 s", state == d.CRITICAL)


def test_calibration_ignores_failed_pose():
    det = d.DrowsinessDetector()
    t, i = 0.0, 0
    while det.state == d.CALIBRATING:
        pitch = None if i % 2 else 10.0          # solvePnP fails on half the frames
        det.update(OPEN_EAR, 0.05, pitch, t, None if i % 2 else 5.0)
        t += DT
        i += 1
    check("calibration: failed head-pose frames are skipped (normal pitch 10, roll 5)",
          det.baseline_pitch == 10.0 and det.baseline_roll == 5.0)


def test_head_event_direction_is_the_main_one():
    # Like the real run: head to the side for 5 s, then a little bit back before coming up
    det, t = calibrated_detector()
    t, _ = run(det, t, 5.0, roll=35.0)
    t, _ = run(det, t, 1.0, pitch=-30.0)
    t, _ = run(det, t, 1.0)
    check("HEAD_NOD event keeps the main direction ('to the side'), not the last one ('back')",
          det.events[-1]["type"] == "HEAD_NOD" and det.events[-1]["direction"] == "to the side")
    t, _ = run(det, t, 3.0, pitch=+30.0)
    t, _ = run(det, t, 1.0)
    check("next head episode starts fresh -> 'down'", det.events[-1]["direction"] == "down")

    # Like the real run: side 2 s, face OUT OF VIEW 10 s, then back 3 s when it comes back
    det, t = calibrated_detector()
    t, _ = run(det, t, 2.0, roll=35.0)
    for _ in range(int(10 * FPS)):
        det.face_lost(t)
        t += DT
    t, _ = run(det, t, 3.0, pitch=-30.0)
    t, _ = run(det, t, 1.0)
    check("out-of-view time counts for the direction the head was going ('to the side', not 'back')",
          det.events[-1]["type"] == "HEAD_NOD" and det.events[-1]["direction"] == "to the side"
          and det.events[-1]["duration_sec"] > 14)


def test_perclos_alarm_does_not_repeat():
    det, t = calibrated_detector()
    alarms_before = len(det.alarm_latencies)
    # ~31% closed for 60 s, then ~28% closed: PERCLOS goes around 30% but stays above 25%
    states = []
    for closed, opened, n in ((1.25, 2.75, 15), (1.1, 2.9, 15)):
        for _ in range(n):
            t, s1 = run(det, t, closed, ear=CLOSED_EAR)
            t, s2 = run(det, t, opened)
            states += s1 + s2
    perclos_alarms = len(det.alarm_latencies) - alarms_before
    check(f"PERCLOS around 30% fires the alarm ONCE (fired {perclos_alarms}x)", perclos_alarms == 1)
    check("PERCLOS 28% (above 25%) -> still DROWSY", det.state == d.DROWSY and "PERCLOS" in det.reason)
    t, states = run(det, t, 40.0)                # eyes open: PERCLOS falls under 25%
    check("PERCLOS under 25% -> alarm off", states[-1] != d.DROWSY)


def test_face_out_of_view_in_printed_alarm():
    import contextlib, io
    det, t = calibrated_detector()
    t, _ = run(det, t, 1.0, pitch=+30.0)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for _ in range(int(2 * FPS)):
            det.face_lost(t)
            t += DT
    check("printed ALARM line says '(face out of view)'",
          "ALARM DROWSY: head down" in out.getvalue() and "(face out of view)" in out.getvalue())


def test_alarm_sound_file():
    import tempfile, os, wave
    with tempfile.TemporaryDirectory() as folder:
        path = d.make_alarm_wav(os.path.join(folder, "alarm.wav"))
        with wave.open(path) as f:
            seconds = f.getnframes() / f.getframerate()
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        check(f"alarm WAV: ~0.64 s long ({seconds:.2f}s)", abs(seconds - 0.64) < 0.02)
        check("alarm WAV: near full volume (loud)", np.abs(samples).max() > 0.9 * 32767)
        quiet = d.make_alarm_wav(os.path.join(folder, "quiet.wav"), volume=0.3)
        with wave.open(quiet) as f:
            q = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        check("ALARM_VOLUME 0.3 -> quieter file", np.abs(q).max() < 0.35 * 32767)


def test_position_guide():
    w, h = 640, 480
    good = (230, 110, 410, 322)                  # width 180/640 = 28%, center (0.5, 0.45)
    check("guide: centered, right size, head straight -> in position",
          d.check_position(good, w, h, 2.0, 3.0, 1.0) == [])
    check("guide: face too small -> 'Move closer'",
          "Move closer to the camera" in d.check_position((290, 170, 350, 250), w, h, 0, 0, 0))
    check("guide: face too big -> 'Move back'",
          "Move back from the camera" in d.check_position((100, 0, 540, 430), w, h, 0, 0, 0))
    check("guide: face on the left of the screen -> 'Move right'",
          "Move right" in d.check_position((40, 110, 220, 322), w, h, 0, 0, 0))
    check("guide: looking down 15 deg (like the 15.5 deg calibration) -> 'Raise your head'",
          d.check_position(good, w, h, 15.5, 0, 0) == ["Raise your head"])
    check("guide: head tilted / turned -> straighten + look at the camera",
          d.check_position(good, w, h, 0, 20, 12) ==
          ["Keep your head straight", "Look straight at the camera"])

    det = d.DrowsinessDetector()
    t = 0.0
    for _ in range(int(3 * FPS)):                # 3 s in position
        det.update(OPEN_EAR, 0.05, 0.0, t, 0.0, in_position=True)
        t += DT
    for _ in range(int(10 * FPS)):               # 10 s OUT of position
        state = det.update(OPEN_EAR, 0.05, 0.0, t, 0.0, in_position=False)
        t += DT
    check("calibration pauses while out of position (no progress, still CALIBRATING)",
          state == d.CALIBRATING and abs(det.calibrator.progress() - 0.6) < 0.02)
    for _ in range(int(2.2 * FPS)):              # back in position: finishes the last 2 s
        state = det.update(OPEN_EAR, 0.05, 0.0, t, 0.0, in_position=True)
        t += DT
    check("calibration finishes after 5 s IN position in total", state == d.ALERT)


def test_profile_save_and_load():
    import tempfile
    det, _ = calibrated_detector()
    profile = det.profile()
    with tempfile.TemporaryDirectory() as folder:
        check("no profile yet -> load returns None (first-time calibration)",
              d.load_profile("ahmed", folder) is None)
        d.save_profile("ahmed", profile, folder)
        loaded = d.load_profile("ahmed", folder)
        check("profile saved and loaded back with the same values",
              loaded is not None and loaded["ear_threshold"] == profile["ear_threshold"]
              and loaded["baseline_pitch"] == profile["baseline_pitch"] and "calibrated_at" in loaded)
        with open(d.profile_path("broken", folder), "w") as f:
            f.write("{not json")
        check("broken profile file -> None (calibrate again, no crash)",
              d.load_profile("broken", folder) is None)

    det2 = d.DrowsinessDetector()
    det2.load_profile(loaded)
    t, states = run(det2, 100.0, 2.5, ear=CLOSED_EAR)
    check("loaded profile: no calibration, detection works from the first frame",
          states[0] == d.ALERT and states[-1] == d.DROWSY)

    failed = d.DrowsinessDetector()
    for i in range(27):                          # very slow camera: 27 frames (< 30) -> calibration fails
        failed.update(OPEN_EAR, 0.05, 0.0, i * 0.6)
    check("failed calibration -> nothing to save", failed.calibrated and failed.profile() is None)


def test_recalibrate_keeps_session_history():
    det, t = calibrated_detector()
    t, _ = run(det, t, 2.5, ear=CLOSED_EAR)
    t, _ = run(det, t, 1.0)
    det.recalibrate()
    check("recalibrate keeps events and alarm latencies",
          len(det.events) == 1 and len(det.alarm_latencies) == 1)


# ---------------------------------------------------------------------------
# Head pose math: make a fake 3D face, rotate it, project to a 640x480 image,
# then check what estimate_head_pose() returns.
def project_face(pitch_down_deg):
    w, h = 640, 480
    a = np.radians(pitch_down_deg)
    # rotation about the camera x axis; positive = face turns toward the floor
    rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    pts = (rot @ d.MODEL_POINTS_3D.T).T + np.array([0, 0, 600.0])
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    img, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), cam, np.zeros(4))
    return img.reshape(-1, 2), w, h


def test_head_pose_math():
    img, w, h = project_face(0)
    pitch, _, _ = d.estimate_head_pose(img, w, h)
    check(f"straight head -> pitch {pitch:.1f} (near 0, not +-180)", abs(pitch) < 3)

    img, w, h = project_face(25)
    pitch_down, _, _ = d.estimate_head_pose(img, w, h)
    check(f"head down 25 deg -> pitch {pitch_down:.1f} (positive, matches HEAD_DOWN_SIGN=+1)",
          pitch_down * d.HEAD_DOWN_SIGN > 20)

    img, w, h = project_face(-25)
    pitch_up, _, _ = d.estimate_head_pose(img, w, h)
    check(f"head up 25 deg -> pitch {pitch_up:.1f} (negative = head back)",
          pitch_up * d.HEAD_DOWN_SIGN < -20)

    check("normalize_angle: 178 -> -2 and -175 -> 5",
          d.normalize_angle(178) == -2 and d.normalize_angle(-175) == 5)


def test_mar_and_ear_math():
    closed_mouth = np.array([[0, 0], [60, 0], [15, -1], [15, 1], [30, -1], [30, 1], [45, -1], [45, 1]], float)
    yawn = np.array([[0, 0], [60, 0], [15, -20], [15, 20], [30, -25], [30, 25], [45, -20], [45, 20]], float)
    check("MAR: closed mouth ~0.03", d.mouth_aspect_ratio(closed_mouth) < 0.1)
    check("MAR: yawn > 0.6", d.mouth_aspect_ratio(yawn) > 0.6)
    eye = np.array([[0, 0], [10, -4], [20, -4], [30, 0], [20, 4], [10, 4]], float)
    check("EAR: open eye ~0.27", abs(d.eye_aspect_ratio(eye) - 8 / 30) < 1e-6)


def test_face_box():
    pts = np.array([[100, 100], [200, 100], [100, 250], [200, 250]], float)
    check("face box: 10% padding around the face", d.face_box(pts, 640, 480) == (90, 85, 210, 265))
    edge = np.array([[0, 0], [100, 100]], float)
    check("face box: stays inside the frame at the edge", d.face_box(edge, 640, 480)[:2] == (0, 0))
    frame = np.zeros((480, 640, 3), np.uint8)
    for state in (d.ALERT, d.WARNING, d.DROWSY, d.CRITICAL, d.CALIBRATING):
        d.draw_face_box(frame, (90, 85, 210, 265), state)
    check("labels: SAFE / WARNING / WAKE UP!",
          (d.STATE_LABELS[d.ALERT], d.STATE_LABELS[d.WARNING], d.STATE_LABELS[d.DROWSY]) ==
          ("SAFE", "WARNING", "WAKE UP!"))
    lock = d.FaceLock()
    first, locked0 = lock.update((100, 100, 200, 200), 0.0)
    final, locked1 = lock.update((100, 100, 200, 200), 1.0)
    check("face lock: starts bigger, then locks exactly on the face",
          (first[2] - first[0]) > 150 and final == (100, 100, 200, 200) and not locked0 and locked1)
    frame = np.zeros((480, 640, 3), np.uint8)
    d.draw_face_box(frame, (500, 380, 639, 479), d.DROWSY, ["EAR 0.11", "HEAD DOWN"], True)
    check("info panel near the frame edge does not crash", True)
    check("colors: green / yellow / red",
          (d.STATE_COLORS[d.ALERT], d.STATE_COLORS[d.WARNING], d.STATE_COLORS[d.CRITICAL]) ==
          (d.GREEN, d.YELLOW, d.RED))


if __name__ == "__main__":
    import contextlib, io
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        with contextlib.redirect_stdout(io.StringIO()) as log:
            try:
                test()
                ok = True
            except AssertionError:
                ok = False
        print(log.getvalue().strip() if not ok else
              "\n".join(l for l in log.getvalue().splitlines() if l.startswith(("PASS", "FAIL"))))
        if not ok:
            raise SystemExit(1)
    print("\nAll tests passed.")
