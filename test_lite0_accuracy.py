
import cv2
import os
import time

# Create folders
os.makedirs("lite0_test/phone", exist_ok=True)
os.makedirs("lite0_test/no_phone", exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open camera")
    exit()

print("Press P: Capture PHONE image")
print("Press N: Capture NO PHONE image")
print("Press Q: Finish")

phone_count = len(os.listdir("lite0_test/phone"))
no_phone_count = len(os.listdir("lite0_test/no_phone"))

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(frame, f"PHONE: {phone_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"NO PHONE: {no_phone_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("DriverGuard Test Dataset Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('p'):
        filename = f"lite0_test/phone/phone_{phone_count + 1}.jpg"
        cv2.imwrite(filename, frame)
        phone_count += 1
        print("Saved:", filename)

    elif key == ord('n'):
        filename = f"lite0_test/no_phone/no_phone_{no_phone_count + 1}.jpg"
        cv2.imwrite(filename, frame)
        no_phone_count += 1
        print("Saved:", filename)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\nCollection finished!")
print("Phone images:", phone_count)
print("No-phone images:", no_phone_count)
