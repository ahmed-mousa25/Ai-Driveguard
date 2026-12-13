
import os
import cv2
import json
import glob
import numpy as np
import mediapipe as mp

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# ---------------- SETTINGS ----------------
MODEL_PATH = "efficientdet_lite0.tflite"
DATA_DIR = "lite0_test"
ANNOTATIONS_PATH = os.path.join(DATA_DIR, "annotations.json")

THRESHOLD = 0.40
IOU_THRESHOLD = 0.50

# ---------------- LOAD DATA ----------------
with open(ANNOTATIONS_PATH, "r") as f:
    annotations = json.load(f)

phone_images = sorted(
    glob.glob(os.path.join(DATA_DIR, "phone", "*.jpg"))
)

no_phone_images = sorted(
    glob.glob(os.path.join(DATA_DIR, "no_phone", "*.jpg"))
)

print("Phone images:", len(phone_images))
print("No-phone images:", len(no_phone_images))

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

# ---------------- LOAD MODEL ----------------
options = vision.ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    category_allowlist=["cell phone"],
    score_threshold=0.1,
    max_results=1
)

detector = vision.ObjectDetector.create_from_options(options)

# ---------------- METRICS ----------------
TP = 0
FP = 0
FN = 0
TN = 0

ap_records = []
positive_count = 0

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area1 = max(0, box1[2]-box1[0]) * max(0, box1[3]-box1[1])
    area2 = max(0, box2[2]-box2[0]) * max(0, box2[3]-box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def detect_phone(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    if not result.detections:
        return None, 0.0

    detection = result.detections[0]
    box = detection.bounding_box

    predicted_box = (
        box.origin_x,
        box.origin_y,
        box.origin_x + box.width,
        box.origin_y + box.height
    )

    score = float(detection.categories[0].score)

    return predicted_box, score


# ---------------- TEST PHONE IMAGES ----------------
for path in phone_images:
    filename = os.path.basename(path)
    image = cv2.imread(path)

    if image is None:
        print("Cannot read:", filename)
        continue

    if filename not in annotations:
        print("Missing annotation:", filename)
        continue

    positive_count += 1

    gt = annotations[filename]

    ground_truth = (
        gt["x"],
        gt["y"],
        gt["x"] + gt["width"],
        gt["y"] + gt["height"]
    )

    predicted_box, score = detect_phone(image)

    correct = (
        predicted_box is not None
        and score >= THRESHOLD
        and calculate_iou(predicted_box, ground_truth) >= IOU_THRESHOLD
    )

    if correct:
        TP += 1
        ap_records.append((score, 1))
        print(f"{filename}: TRUE POSITIVE ({score:.3f})")

    else:
        FN += 1

        if predicted_box is not None and score >= THRESHOLD:
            FP += 1
            ap_records.append((score, 0))
            print(f"{filename}: WRONG BOX ({score:.3f})")
        else:
            print(f"{filename}: FALSE NEGATIVE ({score:.3f})")


# ---------------- TEST NO-PHONE IMAGES ----------------
for path in no_phone_images:
    filename = os.path.basename(path)
    image = cv2.imread(path)

    if image is None:
        print("Cannot read:", filename)
        continue

    predicted_box, score = detect_phone(image)

    if predicted_box is not None and score >= THRESHOLD:
        FP += 1
        ap_records.append((score, 0))
        print(f"{filename}: FALSE POSITIVE ({score:.3f})")
    else:
        TN += 1
        print(f"{filename}: TRUE NEGATIVE")


# ---------------- CALCULATE RESULTS ----------------
precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

total = TP + TN + FP + FN
accuracy = (TP + TN) / total if total else 0

# AP@50 using all predictions with score >= 0.1
ap_records.sort(key=lambda item: item[0], reverse=True)

cum_tp = 0
cum_fp = 0
precision_values = []
recall_values = []

for score, is_tp in ap_records:
    if is_tp:
        cum_tp += 1
    else:
        cum_fp += 1

    precision_values.append(cum_tp / (cum_tp + cum_fp))
    recall_values.append(cum_tp / positive_count if positive_count else 0)

ap50 = 0.0
if positive_count and precision_values:
    recall_values = np.array(recall_values)
    precision_values = np.array(precision_values)

    for r in np.arange(0, 1.01, 0.01):
        eligible = precision_values[recall_values >= r]
        ap50 += (np.max(eligible) if len(eligible) else 0) / 101

# ---------------- PRINT REPORT ----------------
print("\n========== EFFICIENTDET LITE0 RESULTS ==========")
print(f"Threshold: {THRESHOLD}")
print(f"IoU threshold: {IOU_THRESHOLD}")

print(f"\nTP: {TP}")
print(f"FP: {FP}")
print(f"FN: {FN}")
print(f"TN: {TN}")

print(f"\nAccuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")
print(f"AP@50:     {ap50 * 100:.2f}%")

print("================================================")

detector.close()
