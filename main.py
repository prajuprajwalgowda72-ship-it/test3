import time
from collections import deque

import cv2
import mediapipe as mp
import pyautogui

from utils import (
    EMAFilter, eye_aspect_ratio, is_blink, is_pinch, is_fist,
    count_extended_fingers, hand_center, dist2, try_volume_change,
)

# ---------------- PyAutoGUI safety & options ----------------
pyautogui.FAILSAFE = False

# ---------------- MediaPipe setup ----------------
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ---------------- Screen size ----------------
screen_width, screen_height = pyautogui.size()

# ---------------- Smoothing ----------------
pos_x = EMAFilter(alpha=0.25)
pos_y = EMAFilter(alpha=0.25)

# ---------------- Global states ----------------
hud_enabled = True
cursor_locked = False
dragging = False

left_blink_state = False
right_blink_state = False
left_blink_prev = False
right_blink_prev = False

left_blink_start = None
right_blink_start = None

# Blink action thresholds (seconds)
LONG_BLINK_S = 0.5

# Feature toggles (can be changed via HUD menu)
features = {
    "two_finger_scroll": True,
    "air_scroll": True,
    "volume_mode": True,
    "pinch_zoom": True,
    "mouse_wheel_gesture": True,
    "swipe_nav": True,
    "finger_number_actions": True,
}

# Runtime mode state
mode_state = {
    "zoom_active": False,           # when pinch zoom engaged
    "wheel_active": False,          # when mouse wheel gesture engaged
    "volume_active": False,         # when volume mode engaged
}

# For dynamics (velocities / gestures)
hand_center_hist = deque(maxlen=5)
last_zoom_dist = None
last_wheel_pt = None
last_volume_dist = None
last_twofinger_y = None

# Scroll/zoom gains (tune to your liking)
SCROLL_GAIN = 1200    # larger -> faster scroll for same movement (px -> scroll units)
HSCROLL_GAIN = 800
AIR_SCROLL_GAIN = 1500
ZOOM_GAIN = 1500
WHEEL_GAIN = 1400
VOLUME_GAIN = 10      # number of key taps per unit delta

# Swipe thresholds
SWIPE_SPEED_THRESH = 1.2  # normalized units per second


def draw_menu(frame):
    """Simple HUD menu with toggle buttons at top-right. Pinch inside to toggle."""
    h, w, _ = frame.shape
    pad = 12
    x0 = w - 330
    y0 = 20
    item_h = 32
    item_w = 310

    cv2.putText(frame, "Gesture Menu (pinch to toggle)", (x0, y0 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 255, 230), 2)

    items = [
        ("Two-Finger Scroll", "two_finger_scroll"),
        ("Air Scroll", "air_scroll"),
        ("Volume Control", "volume_mode"),
        ("Pinch Zoom (Ctrl+Scroll)", "pinch_zoom"),
        ("Mouse Wheel Gesture", "mouse_wheel_gesture"),
        ("Swipe Navigation", "swipe_nav"),
        ("Finger-Number Actions", "finger_number_actions"),
    ]

    boxes = []
    for i, (label, key) in enumerate(items):
        y = y0 + i * (item_h + 8)
        p1 = (x0, y)
        p2 = (x0 + item_w, y + item_h)
        color = (80, 220, 80) if features[key] else (60, 60, 60)
        cv2.rectangle(frame, p1, p2, color, thickness=2)
        cv2.putText(frame, f"{label}: {'ON' if features[key] else 'OFF'}",
                    (x0 + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2)
        boxes.append((p1, p2, key))
    return boxes


def point_in_box(pt, p1, p2, img_shape):
    """pt is normalized (0..1), convert to pixel and test box hit."""
    h, w = img_shape[:2]
    x_px = int(pt[0] * w)
    y_px = int(pt[1] * h)
    return p1[0] <= x_px <= p2[0] and p1[1] <= y_px <= p2[1]


def main():
    global hud_enabled, cursor_locked, dragging
    global left_blink_prev, right_blink_prev, left_blink_state, right_blink_state
    global left_blink_start, right_blink_start
    global mode_state, last_zoom_dist, last_wheel_pt, last_volume_dist, last_twofinger_y

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    with mp_hands.Hands(
        model_complexity=0, min_detection_confidence=0.6, min_tracking_confidence=0.6, max_num_hands=1
    ) as hands, mp_face_mesh.FaceMesh(
        refine_landmarks=True, min_detection_confidence=0.6, min_tracking_confidence=0.6
    ) as face_mesh:

        prev_t = time.time()
        fps_avg = 0.0

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            hand_res = hands.process(rgb)
            face_res = face_mesh.process(rgb)

            h, w, _ = frame.shape

            # ---------------------- HAND CONTROL & ADVANCED GESTURES ----------------------
            if hand_res.multi_hand_landmarks:
                hand = hand_res.multi_hand_landmarks[0]
                lms = hand.landmark

                # basic cursor with index tip
                idx = lms[8]
                thumb = lms[4]
                mid = lms[12]
                ring = lms[16]

                x = int(idx.x * screen_width)
                y = int(idx.y * screen_height)
                x_s = pos_x.update(x)
                y_s = pos_y.update(y)

                if not cursor_locked:
                    pyautogui.moveTo(x_s, y_s)

                # hand center & velocity
                hc = hand_center(lms)  # (x,y) normalized
                hand_center_hist.append((hc, time.time()))
                vx = vy = 0.0
                if len(hand_center_hist) >= 2:
                    (prev_pt, prev_ts) = hand_center_hist[0]
                    (last_pt, last_ts) = hand_center_hist[-1]
                    dt = max(last_ts - prev_ts, 1e-6)
                    vx = (last_pt[0] - prev_pt[0]) / dt
                    vy = (last_pt[1] - prev_pt[1]) / dt  # +ve downwards

                # MENU: pinch on items to toggle
                if hud_enabled:
                    boxes = draw_menu(frame)
                    if is_pinch((thumb.x, thumb.y), (idx.x, idx.y), threshold=0.04):
                        for (p1, p2, key) in boxes:
                            if point_in_box((idx.x, idx.y), p1, p2, frame.shape):
                                features[key] = not features[key]
                                time.sleep(0.2)  # debounce

                # Click / drag (as before)
                if is_pinch((thumb.x, thumb.y), (idx.x, idx.y), threshold=0.05):
                    pyautogui.click()

                if is_pinch((thumb.x, thumb.y), (mid.x, mid.y), threshold=0.05):
                    if not dragging:
                        pyautogui.mouseDown()
                        dragging = True
                else:
                    if dragging:
                        pyautogui.mouseUp()
                        dragging = False

                # Fist -> lock
                if is_fist(lms):
                    cursor_locked = True

                # ---------------- Two-Finger Scrolling (index + middle) ----------------
                if features["two_finger_scroll"]:
                    idx_up, mid_up, _, _, thumb_up = count_extended_fingers(lms)
                    if idx_up and mid_up and not thumb_up:
                        # vertical two-finger scroll by index Y movement
                        if last_twofinger_y is not None:
                            dy = (idx.y - last_twofinger_y)  # normalized (down positive)
                            amount = int(-dy * SCROLL_GAIN)
                            if amount != 0:
                                pyautogui.scroll(amount)
                        last_twofinger_y = idx.y
                    else:
                        last_twofinger_y = None

                # ---------------- Air Scrolling (hand up/down speed) ----------------
                if features["air_scroll"] and not dragging:
                    if abs(vy) > 0.2:  # small deadzone
                        amount = int(-vy * AIR_SCROLL_GAIN)
                        if amount != 0:
                            pyautogui.scroll(amount)

                # ---------------- Volume Control (thumb-index distance) ----------------
                if features["volume_mode"]:
                    # enable by holding thumb-index pinch lightly (within 0.07) while ring finger curled
                    d = dist2((thumb.x, thumb.y), (idx.x, idx.y)) ** 0.5
                    ring_ext = lms[16].y < lms[14].y  # rough extension flag
                    if d < 0.07 and not ring_ext:
                        mode_state["volume_active"] = True
                        if last_volume_dist is not None:
                            delta = d - last_volume_dist
                            steps = int(-delta * VOLUME_GAIN * 40)  # negative delta -> volume up
                            if steps != 0:
                                try_volume_change(steps)
                        last_volume_dist = d
                    else:
                        mode_state["volume_active"] = False
                        last_volume_dist = None

                # ---------------- Pinch Zoom (Ctrl+Scroll by thumb-index delta) ----------------
                if features["pinch_zoom"]:
                    d = dist2((thumb.x, thumb.y), (idx.x, idx.y)) ** 0.5
                    if is_pinch((thumb.x, thumb.y), (idx.x, idx.y), threshold=0.06):
                        mode_state["zoom_active"] = True
                        if last_zoom_dist is not None:
                            delta = d - last_zoom_dist  # +ve -> zoom out (increase distance)
                            amount = int(delta * ZOOM_GAIN)
                            if amount != 0:
                                # Ctrl+scroll for zoom (works in browsers, editors, etc.)
                                pyautogui.keyDown('ctrl')
                                pyautogui.scroll(amount)
                                pyautogui.keyUp('ctrl')
                        last_zoom_dist = d
                    else:
                        mode_state["zoom_active"] = False
                        last_zoom_dist = None

                # ---------------- Mouse Wheel Gesture (thumb-ring + move) ----------------
                if features["mouse_wheel_gesture"]:
                    if is_pinch((thumb.x, thumb.y), (ring.x, ring.y), threshold=0.055):
                        mode_state["wheel_active"] = True
                        pt = (idx.x, idx.y)
                        if last_wheel_pt is not None:
                            dx = pt[0] - last_wheel_pt[0]
                            dy = pt[1] - last_wheel_pt[1]
                            vs = int(-dy * WHEEL_GAIN * 0.6)
                            hs = int(dx * HSCROLL_GAIN * 0.6)
                            if vs != 0:
                                pyautogui.scroll(vs)
                            if hs != 0 and hasattr(pyautogui, "hscroll"):
                                pyautogui.hscroll(hs)
                        last_wheel_pt = pt
                    else:
                        mode_state["wheel_active"] = False
                        last_wheel_pt = None

                # ---------------- Swipe Navigation (fast left/right) ----------------
                if features["swipe_nav"] and not dragging:
                    if abs(vx) > SWIPE_SPEED_THRESH:
                        if vx < 0:
                            # swipe left -> back
                            pyautogui.hotkey('alt', 'left')
                        else:
                            # swipe right -> forward
                            pyautogui.hotkey('alt', 'right')
                        hand_center_hist.clear()
                        time.sleep(0.2)  # debounce

                # ---------------- Finger-number actions ----------------
                if features["finger_number_actions"]:
                    idx_up, mid_up, ring_up, pinky_up, thumb_up = count_extended_fingers(lms)
                    count = sum([idx_up, mid_up, ring_up, pinky_up, thumb_up])
                    # Only consider if hand is not in scrolling/zoom/wheel modes
                    if not any(mode_state.values()):
                        if count == 1 and idx_up:
                            pyautogui.click(button='left')
                            time.sleep(0.15)
                        elif count == 2 and idx_up and mid_up:
                            pyautogui.click(button='right')
                            time.sleep(0.15)
                        elif count == 3 and idx_up and mid_up and ring_up:
                            pyautogui.click(button='middle')
                            time.sleep(0.15)
                        elif count == 5:
                            cursor_locked = False

            else:
                last_twofinger_y = None
                last_zoom_dist = None
                last_wheel_pt = None
                last_volume_dist = None

            # ---------------------- BLINK CONTROL ----------------------
            if face_res.multi_face_landmarks:
                face = face_res.multi_face_landmarks[0]

                # Left eye
                left_idx = [33, 160, 158, 133, 153, 144]
                left_eye = [(face.landmark[i].x, face.landmark[i].y) for i in left_idx]
                left_ear = eye_aspect_ratio(left_eye)
                left_now = is_blink(left_ear)

                # track duration
                t_now = time.time()
                if left_now:
                    if left_blink_start is None:
                        left_blink_start = t_now
                else:
                    if left_blink_start is not None:
                        dur = t_now - left_blink_start
                        if dur >= LONG_BLINK_S:
                            # long left blink -> double click
                            pyautogui.doubleClick()
                        else:
                            # short blink -> left click
                            pyautogui.click(button='left')
                    left_blink_start = None

                left_blink_prev = left_now
                left_blink_state = left_now

                # Right eye
                right_idx = [362, 385, 387, 263, 373, 380]
                right_eye = [(face.landmark[i].x, face.landmark[i].y) for i in right_idx]
                right_ear = eye_aspect_ratio(right_eye)
                right_now = is_blink(right_ear)

                if right_now:
                    if right_blink_start is None:
                        right_blink_start = t_now
                else:
                    if right_blink_start is not None:
                        dur = t_now - right_blink_start
                        if dur >= LONG_BLINK_S:
                            # long right blink -> click-and-hold 300ms
                            pyautogui.mouseDown()
                            time.sleep(0.3)
                            pyautogui.mouseUp()
                        else:
                            # short blink -> right click
                            pyautogui.click(button='right')
                    right_blink_start = None

                right_blink_prev = right_now
                right_blink_state = right_now

            # ---------------------- DRAW HUD ----------------------
            now = time.time()
            fps = 1.0 / max(now - prev_t, 1e-6)
            fps_avg = 0.9 * fps_avg + 0.1 * fps if fps_avg > 0 else fps
            prev_t = now

            if hud_enabled:
                # draw hands
                if hand_res.multi_hand_landmarks:
                    for hl in hand_res.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hl, mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style()
                        )
                # draw face
                if face_res.multi_face_landmarks:
                    for fl in face_res.multi_face_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, fl, mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                        )
                        mp_drawing.draw_landmarks(
                            frame, fl, mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
                        )

                cv2.putText(frame, f"FPS: {int(fps_avg)}", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"Locked: {cursor_locked}", (12, 56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"Drag: {dragging}", (12, 84),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 0), 2)

                # Mode badges
                badges = []
                if mode_state["zoom_active"]: badges.append("ZOOM")
                if mode_state["wheel_active"]: badges.append("WHEEL")
                if mode_state["volume_active"]: badges.append("VOLUME")
                txt = " | ".join(badges)
                if txt:
                    cv2.putText(frame, txt, (12, 114),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 255), 2)

                # menu on right
                draw_menu(frame)

                cv2.putText(frame, "Keys: [q] quit  [h] HUD  [l] unlock", (12, h - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 255, 220), 2)

            cv2.imshow("Gesture Control Pro", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('h'):
                hud_enabled = not hud_enabled
            elif k == ord('l'):
                cursor_locked = False

        if dragging:
            try:
                pyautogui.mouseUp()
            except Exception:
                pass

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
