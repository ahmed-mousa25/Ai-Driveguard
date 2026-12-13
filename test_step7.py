"""
Tests for Step 7 (no camera needed):  python test_step7.py
The phone logic is fed fake probabilities at 30 FPS.
If phone_model.tflite is next to this file, it is also loaded and run once.
"""
import os

import numpy as np

import step7_drive_guard as s7

FPS = 30
passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print("PASS", name)
    else:
        failed += 1
        print("FAIL", name)


def feed(det, probs_per_sec, t0=0.0):
    """probs_per_sec: list of (seconds, prob). Returns the time after the last frame."""
    t = t0
    for sec, p in probs_per_sec:
        for _ in range(int(sec * FPS)):
            det.update(p, t)
            t += 1 / FPS
    return t


# 1. No phone -> OK
d = s7.PhoneDetector()
feed(d, [(5, 0.1)])
check("no phone stays OK", d.state == s7.PHONE_OK and not d.events)

# 2. Phone 1.5 s -> WARNING, no beep
d = s7.PhoneDetector()
feed(d, [(1.6, 0.9)])
check("phone 1.5s -> WARNING", d.state == s7.PHONE_WARNING and not d.should_beep())

# 3. Phone 4 s -> alarm + beep, fast
d = s7.PhoneDetector()
feed(d, [(4, 0.9)])
check("phone 4s -> PHONE alarm", d.state == s7.PHONE_ALARM and d.should_beep())
check("alarm latency < 2 s", d.alarm_latencies and max(d.alarm_latencies) < 2.0)

# 4. Event logged when the phone goes away, with the right duration
feed(d, [(2, 0.05)], t0=4.0)
check("PHONE_USE event logged", len(d.events) == 1 and d.events[0]["type"] == "PHONE_USE")
check("event duration ~4s", d.events and 3.5 <= d.events[0]["duration_sec"] <= 4.5)
check("back to OK after phone down", d.state == s7.PHONE_OK)

# 5. Short phone glance (2 s) -> no event
d = s7.PhoneDetector()
feed(d, [(2, 0.9), (2, 0.05)])
check("2s phone -> no event", not d.events)

# 6. One noisy frame (model flicker) does not trigger anything
d = s7.PhoneDetector()
feed(d, [(1, 0.1), (1 / FPS, 0.99), (1, 0.1)])
check("single noisy frame ignored", d.state == s7.PHONE_OK and d.seconds(2.0) == 0.0)

# 7. One bad frame in the middle of real phone use does not reset the timer
d = s7.PhoneDetector()
feed(d, [(2, 0.9), (2 / FPS, 0.0), (1.5, 0.9)])
check("short dropout does not reset the timer", d.state == s7.PHONE_ALARM)

# 8. Preprocessing: shape and range like training
frame = np.random.randint(0, 256, (480, 640, 3), np.uint8)
x = s7.preprocess(frame, 224, "0_255")
check("input shape 1x224x224x3", x.shape == (1, 224, 224, 3))
check("team model: raw pixels 0..255", x.min() >= 0 and x.max() <= 255 and x.max() > 1)
x = s7.preprocess(frame, 224, "-1_1")
check("MobileNetV2 model: range -1..1", x.min() >= -1.0 and x.max() <= 1.0)
frame[:] = (255, 0, 0)  # pure BLUE in BGR -> must become channel 2 in RGB
x = s7.preprocess(frame, 224, "0_255")
check("BGR -> RGB", x[0, ..., 2].mean() > 254 and x[0, ..., 0].mean() < 1)

# 9. The real model (only if downloaded)
if os.path.isfile(s7.PHONE_MODEL_FILE):
    s7.load_config()
    m = s7.PhoneModel()
    p = m.probability(np.random.randint(0, 256, (480, 640, 3), np.uint8))
    check(f"model runs, prob={p:.3f}", 0.0 <= p <= 1.0)
else:
    print("SKIP model test (phone_model.tflite not here yet)")

# 10. The ready-made phone detector (downloads efficientdet_lite0.tflite on the first run)
try:
    det = s7.PhoneObjectDetector()
    black = det.probability(np.zeros((480, 640, 3), np.uint8))
    check(f"detector: black frame is NOT a phone (score {black:.2f})", black < s7.DETECTOR_THRESHOLD)
except Exception as e:
    print("SKIP detector test:", e)

print(f"\n{passed} passed, {failed} failed")
