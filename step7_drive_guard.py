"""
Step 7: Drive Guard on the laptop webcam = drowsiness (Step 6) + phone use (new model).

What is new here:
- DEFAULT (--phone detector): MediaPipe's ready-made Object Detector (EfficientDet-Lite0,
  trained on COCO, which has a "cell phone" class). No training needed and it works from the
  FRONT camera. The model file (efficientdet_lite0.tflite, 14 MB) is downloaded on the first run.
  Tuning:  --threshold 0.2  (catch more)   --detector lite2  (more accurate, slower)
  The score = how sure it is that a phone is in the picture; a box is drawn around the phone.
- --phone classifier: the State Farm model instead. phone_model.tflite looks at the WHOLE frame and gives the probability that the driver
  is using a phone. Works with the team's EfficientNet model (driverguard_model.tflite,
  renamed) and with the MobileNetV2 notebook model.
- The model is run with LiteRT (pip install ai-edge-litert, small, does not touch MediaPipe).
  If LiteRT is not installed, OpenCV's cv2.dnn is tried (works for the MobileNetV2 model only).
- If model_config.json is next to the model, its "threshold" and "input_size" are used.
- Phone in hand for 1 s  -> WARNING (no sound)
  Phone in hand for 3 s  -> PHONE alarm + sound   (company_settings.phone_sec = 3.0)
  When it ends, an event PHONE_USE is printed, same shape as the Step 6 events.
- All the Step 6 drowsiness logic is reused AS IS (imported, not copied).

Run (from the folder that has step6_full_drowsiness.py):
    python step7_drive_guard.py                         # drowsiness + phone (ready-made detector)
    python step7_drive_guard.py --phone classifier      # State Farm model (phone_model.tflite)
    python step7_drive_guard.py --threshold 0.2 --detector lite2   # more sensitive + accurate
    python step7_drive_guard.py --no-phone              # drowsiness only
Keys: q = quit, c = calibrate again
"""
import argparse
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

# Step 6 must be in the same folder (or in ../drowsiness, like in the project files)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "drowsiness"))
import step6_full_drowsiness as s6  # noqa: E402

# =============================================================================
# SETTINGS (seconds)
# =============================================================================
# ---- Ready-made detector (default) ----
# lite0 = fast (14 MB). lite2 = more accurate, about 2-3x slower (23 MB). Pick with --detector
DETECTOR_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/"
                "{name}/float32/latest/{name}.tflite")
DETECTOR_NAME = "efficientdet_lite0"
DETECTOR_THRESHOLD = 0.30   # "cell phone" score above this = phone (tune on the webcam)
PHONE_EVERY_N_FRAMES = 2     # run the phone model every 2nd frame (keeps the video smooth)

# ---- State Farm classifier (--phone classifier) ----
PHONE_MODEL_FILE = os.path.join(HERE, "phone_model.tflite")
PHONE_CONFIG_FILE = os.path.join(HERE, "model_config.json")  # optional, overrides the 2 below
PHONE_IMG_SIZE = 224         # must match training
PHONE_THRESHOLD = 0.5        # average probability above this = phone in hand
# How the model wants the pixels:
#   "0_255" = raw pixels (EfficientNet: the scaling is inside the model) <- team model
#   "-1_1"  = pixel / 127.5 - 1 (MobileNetV2 from train_phone_model.ipynb)
PHONE_INPUT_RANGE = "0_255"
PHONE_SMOOTH_SEC = 0.5       # average the model output over the last 0.5 s (removes flicker)
PHONE_WARNING_SEC = 1.0      # phone 1 s -> WARNING
PHONE_SEC = 3.0              # phone 3 s -> alarm + beep (company_settings.phone_sec)
PHONE_GAP_SEC = 0.5          # phone must be gone this long before the timer resets

PHONE_OK, PHONE_WARNING, PHONE_ALARM = "OK", "WARNING", "PHONE"


# =============================================================================
# PHONE MODEL
# =============================================================================
def load_config(path=PHONE_CONFIG_FILE):
    """Reads threshold / input_size from model_config.json (the file that came with the model)."""
    global PHONE_THRESHOLD, PHONE_IMG_SIZE, PHONE_INPUT_RANGE
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    PHONE_THRESHOLD = float(cfg.get("threshold", PHONE_THRESHOLD))
    PHONE_IMG_SIZE = int(cfg.get("input_size", [PHONE_IMG_SIZE])[0])
    PHONE_INPUT_RANGE = cfg.get("input_range", PHONE_INPUT_RANGE)
    print(f"{os.path.basename(path)}: threshold {PHONE_THRESHOLD}, size {PHONE_IMG_SIZE}, "
          f"input {PHONE_INPUT_RANGE}")


def preprocess(frame_bgr, size=None, input_range=None):
    """Same as training: resize the WHOLE frame, BGR -> RGB, then scale the pixels.
    Returns (1, size, size, 3) float32 (channels last, like TFLite)."""
    size = size or PHONE_IMG_SIZE
    input_range = input_range or PHONE_INPUT_RANGE
    img = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    if input_range == "-1_1":
        img = img / 127.5 - 1.0
    return img[None]


class PhoneObjectDetector:
    """MediaPipe Object Detector, only the "cell phone" class.
    probability() = score of the most certain phone in the frame (0 if none); self.box = its box."""

    def __init__(self, name=None):
        name = name or DETECTOR_NAME
        path = os.path.join(HERE, name + ".tflite")
        if not os.path.isfile(path):
            print(f"Downloading the phone detector {name} (first run only) -> {path}")
            import urllib.request
            urllib.request.urlretrieve(DETECTOR_URL.format(name=name), path + ".part")
            os.replace(path + ".part", path)     # no half file if the download breaks
        from mediapipe.tasks.python import BaseOptions, vision
        import mediapipe as mp
        self.mp = mp
        self.detector = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=path),
            category_allowlist=["cell phone"], score_threshold=0.1, max_results=1))
        self.box = None
        print(f"Phone detector: MediaPipe {name} (cell phone)")

    def probability(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not result.detections:
            self.box = None
            return 0.0
        d = result.detections[0]
        b = d.bounding_box
        self.box = (b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height)
        return float(d.categories[0].score)


class PhoneModel:
    def __init__(self, path=PHONE_MODEL_FILE):
        self.box = None             # a classifier has no box
        self.interpreter = self.net = None
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            Interpreter = None
        if Interpreter is not None:
            self.interpreter = Interpreter(model_path=path)
            self.interpreter.allocate_tensors()
            self.inp = self.interpreter.get_input_details()[0]["index"]
            self.out = self.interpreter.get_output_details()[0]["index"]
            print("Phone model runs with LiteRT")
        else:
            try:
                self.net = cv2.dnn.readNetFromTFLite(path)
            except cv2.error:
                raise SystemExit("ERROR: OpenCV can't read this model. Install LiteRT once:\n"
                                 "    pip install ai-edge-litert")
            print("Phone model runs with OpenCV")

    def probability(self, frame_bgr):
        x = preprocess(frame_bgr)
        if self.interpreter is not None:
            self.interpreter.set_tensor(self.inp, x)
            self.interpreter.invoke()
            return float(self.interpreter.get_tensor(self.out).ravel()[0])
        self.net.setInput(x.transpose(0, 3, 1, 2))      # OpenCV wants channels first
        return float(self.net.forward().ravel()[0])


# =============================================================================
# PHONE LOGIC (pure: takes probabilities + time, easy to test without a camera)
# =============================================================================
class PhoneDetector:
    def __init__(self):
        self.history = deque()                     # (t, prob) of the last PHONE_SMOOTH_SEC
        self.timer = s6.SustainedTimer(PHONE_GAP_SEC)
        self.avg_prob = 0.0
        self.state = PHONE_OK
        self.alarm_start = None                    # when the 3 s rule became true
        self.alarm_latencies = []
        self.events = []
        self.box = None                            # where the phone is (detector only)
        self.last_prob = 0.0

    def update(self, prob, t):
        self.last_prob = prob
        self.history.append((t, prob))
        while self.history and t - self.history[0][0] > PHONE_SMOOTH_SEC:
            self.history.popleft()
        self.avg_prob = sum(p for _, p in self.history) / len(self.history)

        sec = self.timer.update(self.avg_prob >= PHONE_THRESHOLD, t)
        if self.timer.finished_duration is not None and self.timer.finished_duration >= PHONE_SEC:
            event = {"type": "PHONE_USE", "start_time": round(self.timer.finished_start, 2),
                     "duration_sec": round(self.timer.finished_duration, 2)}
            self.events.append(event)
            print("EVENT:", event)

        old = self.state
        if sec >= PHONE_SEC:
            self.state = PHONE_ALARM
        elif sec >= PHONE_WARNING_SEC:
            self.state = PHONE_WARNING
        else:
            self.state = PHONE_OK

        if self.state == PHONE_ALARM and old != PHONE_ALARM:
            rule_true_at = self.timer.start + PHONE_SEC
            self.alarm_latencies.append(max(0.0, t - rule_true_at))
            print(f"ALARM: phone in hand for {sec:.1f}s "
                  f"(alarm {self.alarm_latencies[-1] * 1000:.0f} ms after the rule)")
        return self.state

    def seconds(self, t):
        return self.timer.duration(t)

    def should_beep(self):
        return self.state == PHONE_ALARM


# =============================================================================
# CAMERA LOOP (Step 6 loop + the phone part)
# =============================================================================
def draw_phone(frame, phone, t):
    """Bottom-right panel: probability, seconds, state. Big red text when the alarm is on."""
    h, w = frame.shape[:2]
    color = {PHONE_OK: s6.GREEN, PHONE_WARNING: s6.YELLOW, PHONE_ALARM: s6.RED}[phone.state]
    text = f"PHONE {phone.avg_prob:.2f}  {phone.seconds(t):.1f}s  {phone.state}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(frame, text, (w - tw - 20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if getattr(phone, "box", None) is not None and phone.avg_prob >= PHONE_THRESHOLD:
        x1, y1, x2, y2 = phone.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"phone {phone.last_prob:.2f}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if phone.state == PHONE_ALARM:
        cv2.putText(frame, "PUT THE PHONE DOWN!", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, s6.RED, 3)


def run_loop(cap, face_mesh, detector, face_lock, window, driver_id, phone_model, phone):
    last_beep = 0.0
    frame_no = 0
    alarm_sound = s6.prepare_alarm_sound()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.monotonic()

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # ---- Phone: on the clean frame, before anything is drawn on it ----
        frame_no += 1
        if phone_model is not None and detector.calibrated and frame_no % PHONE_EVERY_N_FRAMES == 0:
            phone.update(phone_model.probability(frame), t)
            phone.box = phone_model.box

        # ---- Drowsiness: exactly the Step 6 loop ----
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        was_calibrated = detector.calibrated
        hints, in_position = ["Put your face inside the oval"], False

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            ear = (s6.eye_aspect_ratio(s6.to_pixels(lm, s6.LEFT_EYE, w, h)) +
                   s6.eye_aspect_ratio(s6.to_pixels(lm, s6.RIGHT_EYE, w, h))) / 2.0
            mar = s6.mouth_aspect_ratio(s6.to_pixels(lm, s6.MOUTH, w, h))
            pose = s6.estimate_head_pose(s6.to_pixels(lm, s6.POSE_IDS, w, h), w, h)
            pitch, yaw, roll = pose if pose else (None, None, None)

            all_points = np.array([(p.x * w, p.y * h) for p in lm])
            if not detector.calibrated:
                hints = s6.check_position(s6.face_box(all_points, w, h, pad=0.0), w, h, pitch, yaw, roll)
                in_position = not hints
            state = detector.update(ear, mar, pitch, t, roll, in_position)

            shown_box, locked = face_lock.update(s6.face_box(all_points, w, h), t)
            direction = detector.head_direction if detector.head_timer.duration(t) > 0 else "OK"
            info = [
                f"EAR {ear:.2f}   EYES CLOSED {detector.eye_timer.duration(t):.1f}s",
                f"HEAD {direction.upper()}   MAR {mar:.2f}",
                f"PERCLOS {detector.perclos:.0%}   YAWNS {len(detector.yawn_times)}",
            ]
            s6.draw_face_box(frame, shown_box, state, info, locked)
            s6.put(frame, f"EAR: {ear:.3f} (thr {detector.ear_threshold:.3f})   MAR: {mar:.2f}", 30)
            s6.put(frame, f"Eyes closed: {detector.eye_timer.duration(t):.1f}s   "
                          f"Head tilted: {detector.head_timer.duration(t):.1f}s", 55)
        else:
            state = detector.face_lost(t)
            face_lock.lost()
            s6.put(frame, "No face detected", 40, (0, 0, 255), 0.8)

        if detector.calibrated and not was_calibrated:
            profile = detector.profile()
            if profile:
                print(f"Profile saved: {s6.save_profile(driver_id, profile)}")
            else:
                print("Calibration failed: profile NOT saved. Press c to try again.")

        color = s6.STATE_COLORS[state]
        if state == s6.CALIBRATING:
            progress = detector.calibrator.progress(t)
            s6.put(frame, f"CALIBRATING {progress:.0%}", 145, color, 0.8, 2)
            s6.draw_guide(frame, in_position, hints, progress)
        else:
            if state != s6.ALERT or results.multi_face_landmarks:
                s6.put(frame, f"STATE: {state}  {detector.reason}", 145, color, 0.9, 3)
            if phone_model is not None:
                draw_phone(frame, phone, t)

        # ---- One alarm for both: drowsy OR phone ----
        alarm = detector.should_beep() or (phone_model is not None and phone.should_beep())
        if alarm:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), s6.RED, 10)
            if t - last_beep > s6.BEEP_COOLDOWN_SEC:
                s6.beep(alarm_sound)
                last_beep = t

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        if key in (ord('c'), ord('C')):
            detector.recalibrate()
            print("Calibrating again: put your face inside the oval...")
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break


def main():
    parser = argparse.ArgumentParser(description="Drive Guard: drowsiness + phone use")
    parser.add_argument("--driver", default=s6.DEFAULT_DRIVER_ID)
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--no-phone", action="store_true", help="drowsiness only")
    parser.add_argument("--phone", choices=["detector", "classifier"], default="detector",
                        help="detector = ready-made MediaPipe phone detector (default); "
                             "classifier = State Farm model phone_model.tflite")
    parser.add_argument("--model", default=PHONE_MODEL_FILE, help="path to phone_model.tflite")
    parser.add_argument("--detector", choices=["lite0", "lite2"], default="lite0",
                        help="lite0 = fast (default), lite2 = more accurate but slower")
    parser.add_argument("--threshold", type=float, default=None,
                        help=f"phone score needed (default {DETECTOR_THRESHOLD}). "
                             f"Lower = catches more phones, but more false alarms")
    args = parser.parse_args()

    global PHONE_THRESHOLD
    phone_model = None
    if not args.no_phone and args.phone == "detector":
        try:
            phone_model = PhoneObjectDetector("efficientdet_" + args.detector)
        except Exception as e:      # no internet on the first run, old MediaPipe, ...
            print(f"ERROR: could not start the phone detector: {e}\n"
                  f"Download {DETECTOR_URL.format(name='efficientdet_' + args.detector)}\n"
                  f"and put it next to this file, "
                  f"or run with --no-phone.")
            return
        PHONE_THRESHOLD = args.threshold if args.threshold is not None else DETECTOR_THRESHOLD
        print(f"Phone alarm when the score stays above {PHONE_THRESHOLD} for {PHONE_SEC:.0f} s")
    elif not args.no_phone:
        if not os.path.isfile(args.model):
            print(f"ERROR: {args.model} not found. Download it from the Kaggle notebook output "
                  f"and put it next to this file (or run with --no-phone).")
            return
        load_config(os.path.join(os.path.dirname(os.path.abspath(args.model)), "model_config.json"))
        phone_model = PhoneModel(args.model)
        print(f"Phone model loaded: {args.model} (alarm above {PHONE_THRESHOLD})")
    phone = PhoneDetector()

    import mediapipe as mp
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        face_mesh.close()
        return

    detector = s6.DrowsinessDetector()
    profile = None if args.recalibrate else s6.load_profile(args.driver)
    if profile:
        detector.load_profile(profile)
        print(f"Driver '{args.driver}': profile loaded. No calibration needed.")
    else:
        print(f"Driver '{args.driver}': first-time calibration. Face inside the oval, eyes open.")
    print("Keys: q = quit, c = calibrate again")

    window = "Step 7 - Drive Guard (drowsiness + phone)"
    try:
        run_loop(cap, face_mesh, detector, s6.FaceLock(), window, args.driver, phone_model, phone)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()

    latencies = detector.alarm_latencies + phone.alarm_latencies
    if latencies:
        print(f"Alarm latency: max {max(latencies) * 1000:.0f} ms over {len(latencies)} alarms "
              f"(target < 2000 ms)")
    print(f"Events this session: {len(detector.events)} drowsiness, {len(phone.events)} phone")


if __name__ == "__main__":
    main()
