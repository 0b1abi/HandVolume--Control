import cv2
import mediapipe as mp
import numpy as np
import math
import time
import sys
import platform
import subprocess

# --------------------------------
# Volume control helper (Windows/Linux)
# --------------------------------
class VolumeController:
    def __init__(self):
        self.os = platform.system().lower()

        if self.os.startswith("win"):
            try:
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self.volume = cast(interface, POINTER(IAudioEndpointVolume))
                self.min_vol, self.max_vol = self.volume.GetVolumeRange()[:2]
            except Exception as e:
                print("❌ Pycaw initialization failed:", e)
                print("➡️ Install missing modules: pip install pycaw comtypes")
                raise
        elif self.os.startswith("linux"):
            self.min_vol, self.max_vol = 0.0, 100.0
        else:
            raise NotImplementedError(f"Volume control not supported on {self.os}")

    def set_volume_normalized(self, value: float):
        value = max(0.0, min(1.0, value))
        if self.os.startswith("win"):
            vol_db = self.min_vol + (self.max_vol - self.min_vol) * value
            self.volume.SetMasterVolumeLevel(vol_db, None)
        elif self.os.startswith("linux"):
            subprocess.run(["amixer", "sset", "Master", f"{int(value * 100)}%"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def get_volume_percent(self):
        if self.os.startswith("win"):
            cur_db = self.volume.GetMasterVolumeLevel()
            percent = int(100 * (cur_db - self.min_vol) / (self.max_vol - self.min_vol))
            return max(0, min(100, percent))
        elif self.os.startswith("linux"):
            try:
                out = subprocess.check_output(["amixer", "get", "Master"]).decode()
                import re
                match = re.search(r"\[(\d{1,3})%\]", out)
                if match:
                    return int(match.group(1))
            except Exception:
                return 0
        return 0


# --------------------------------
# Initialize camera and MediaPipe
# --------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Unable to open webcam. Check camera access permissions.")
    sys.exit(1)

cap.set(3, 1280)
cap.set(4, 720)

try:
    vol_ctrl = VolumeController()
except Exception:
    sys.exit(1)

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.6)

prev_volume = 0.0
smoothness = 7
pTime = 0

print("✅ Hand Volume Control started. Press ESC to quit.")

try:
    while True:
        success, img = cap.read()
        if not success:
            print("⚠️ Frame not captured from webcam.")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        h, w, _ = img.shape

        volume_bar = 400
        volume_percent = vol_ctrl.get_volume_percent()

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            lm_list = [(int(lm.x * w), int(lm.y * h), lm.z) for lm in hand_landmarks.landmark]
            x1, y1, _ = lm_list[4]
            x2, y2, _ = lm_list[8]

            cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

            length = math.hypot(x2 - x1, y2 - y1)
            min_len, max_len = 20, 250
            length = np.clip(length, min_len, max_len)
            norm = (length - min_len) / (max_len - min_len)

            vol_smooth = prev_volume + (norm - prev_volume) / smoothness
            prev_volume = vol_smooth

            vol_ctrl.set_volume_normalized(vol_smooth)

            volume_percent = int(vol_smooth * 100)
            volume_bar = int(np.interp(vol_smooth * 100, [0, 100], [650, 150]))

            if length < min_len + 10:
                cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 15, (0, 0, 255), cv2.FILLED)

        cv2.rectangle(img, (50, 150), (85, 650), (255, 255, 255), 3)
        cv2.rectangle(img, (50, volume_bar), (85, 650), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, f'{volume_percent}%', (40, 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (1000, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Hand Volume Control", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("👋 Exited cleanly.")


