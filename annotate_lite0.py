
import cv2
import os
import json
import glob

IMAGE_DIR = "lite0_test/phone"
OUTPUT_FILE = "lite0_test/annotations.json"

images = sorted(
    glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) +
    glob.glob(os.path.join(IMAGE_DIR, "*.png"))
)

annotations = {}

if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r") as f:
        annotations = json.load(f)

print("Images found:", len(images))

for index, path in enumerate(images):
    filename = os.path.basename(path)

    if filename in annotations:
        print("Already annotated:", filename)
        continue

    image = cv2.imread(path)

    if image is None:
        print("Cannot read:", path)
        continue

    print(f"\nImage {index + 1}/{len(images)}: {filename}")
    print("Drag a rectangle around the phone.")
    print("Press ENTER or SPACE to confirm.")

    x, y, w, h = cv2.selectROI(
        "Select Phone Bounding Box",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print("No box selected. Skipped.")
        continue

    annotations[filename] = {
        "x": int(x),
        "y": int(y),
        "width": int(w),
        "height": int(h),
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0])
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(annotations, f, indent=4)

    print("Saved annotation:", filename)

print("\nAnnotation finished!")
print("Total annotated:", len(annotations))
print("Saved to:", OUTPUT_FILE)
