import numpy as np
from math import hypot
import platform

# Optional Windows volume control
def try_volume_change(steps):
    """
    steps > 0 => volume down (negative delta means louder in our mapping)
    steps < 0 => volume up
    First try OS media keys via pyautogui (works on many setups).
    If Windows & pycaw exists, use granular control.
    """
    try:
        import pyautogui
        if steps == 0:
            return
        key = 'volumedown' if steps > 0 else 'volumeup'
        for _ in range(abs(int(steps))):
            pyautogui.press(key)
        return
    except Exception:
        pass

    # Windows granular fallback
    if platform.system() == "Windows":
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            vol = volume.GetMasterVolumeLevelScalar()
            vol += -0.02 * np.sign(steps) * min(abs(steps), 5)
            vol = float(np.clip(vol, 0.0, 1.0))
            volume.SetMasterVolumeLevelScalar(vol, None)
        except Exception:
            pass  # ignore if pycaw not installed

class EMAFilter:
    def __init__(self, alpha=0.3):
        self.alpha = float(alpha)
        self.state = None

    def update(self, value):
        v = float(value)
        if self.state is None:
            self.state = v
        else:
            self.state = self.alpha * v + (1 - self.alpha) * self.state
        return self.state

def eye_aspect_ratio(eye):
    """
    EAR = (||p1 - p5|| + ||p2 - p4||) / (2 * ||p0 - p3||)
    eye: list/tuple of 6 (x,y)
    """
    p0, p1, p2, p3, p4, p5 = [np.array(p, dtype=float) for p in eye]
    A = np.linalg.norm(p1 - p5)
    B = np.linalg.norm(p2 - p4)
    C = np.linalg.norm(p0 - p3) + 1e-6
    return float((A + B) / (2.0 * C))

def is_blink(ear, threshold=0.21):
    return ear < threshold

def _dist(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])

def dist2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx*dx + dy*dy

def is_pinch(a, b, threshold=0.05):
    return _dist(a, b) < threshold

def is_fist(landmarks):
    """
    landmarks: 21 MediaPipe points
    Condition: fingertips y > PIP y (folded). y grows downward.
    """
    pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    for tip, pip in pairs:
        if not (landmarks[tip].y > landmarks[pip].y + 0.02):
            return False
    return True

def hand_center(landmarks):
    """Return (x,y) normalized center of hand (average of all landmarks)."""
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return (sum(xs) / len(xs), sum(ys) / len(ys))

def count_extended_fingers(landmarks):
    """
    Return booleans (index, middle, ring, pinky, thumb) extended.
    Heuristic using tip vs pip y for fingers; thumb uses x relative to MCP.
    """
    idx = landmarks
    # y axis downwards; finger extended => tip.y < pip.y
    idx_up   = idx[8].y  < idx[6].y  - 0.02
    mid_up   = idx[12].y < idx[10].y - 0.02
    ring_up  = idx[16].y < idx[14].y - 0.02
    pinky_up = idx[20].y < idx[18].y - 0.02

    # thumb: check tip x vs IP x relative to wrist orientation
    # If palm facing camera, thumb direction varies; simple heuristic:
    thumb_up = idx[4].x < idx[3].x - 0.02 if idx[17].x < idx[5].x else idx[4].x > idx[3].x + 0.02

    return idx_up, mid_up, ring_up, pinky_up, thumb_up
