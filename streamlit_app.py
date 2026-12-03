import threading
import time

import av
import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from hand_effects import (
    DISPLAY_WIDTH,
    FINGER_NAMES,
    HEART_MAX_PARTICLES,
    HEART_SPAWN_EVERY,
    HOLD_TIME,
    MODEL_COMPLEXITY,
    PROCESS_WIDTH,
    Disco,
    Hearts,
    Rain,
    fingers_up,
    is_finger_heart,
    is_rock,
    is_thumb_down,
    mp_draw,
    mp_hands,
    mp_selfie,
    two_hand_heart,
)


class HandEffectsProcessor:
    def __init__(self):
        self._lock = threading.Lock()
        self._closed = True

    def _initialize(self):
        self.hands = mp_hands.Hands(
            max_num_hands=2,
            model_complexity=MODEL_COMPLEXITY,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.selfie = mp_selfie.SelfieSegmentation(model_selection=1)
        self.rain, self.hearts, self.disco = Rain(), Hearts(), Disco()
        self.last_seen = {"rain": 0.0, "heart": 0.0, "disco": 0.0}
        self.power = {"rain": 1, "heart": 1, "disco": 1}
        self.spawn_tick = 0
        self._closed = False

    def close(self):
        with self._lock:
            if not self._closed:
                self.hands.close()
                self.selfie.close()
                self._closed = True

    def process(self, video_frame):
        with self._lock:
            if self._closed:
                self._initialize()

            raw = video_frame.to_ndarray(format="bgr24")
            raw = cv2.flip(raw, 1)
            fh, fw = raw.shape[:2]

            if fw > PROCESS_WIDTH:
                small = cv2.resize(
                    raw, (PROCESS_WIDTH, int(fh * PROCESS_WIDTH / fw))
                )
            else:
                small = raw
            frame = cv2.resize(
                raw, (DISPLAY_WIDTH, int(fh * DISPLAY_WIDTH / fw))
            )
            h, w = frame.shape[:2]
            scale = w / 640.0
            now = time.time()
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            result = self.hands.process(rgb)

            counts = {"rain": 0, "heart": 0, "disco": 0}
            heart_points = []
            big_points = []

            if result.multi_hand_landmarks:
                hand_list = [hand.landmark for hand in result.multi_hand_landmarks]
                center = two_hand_heart(hand_list)

                for index, hand in enumerate(result.multi_hand_landmarks):
                    landmarks = hand.landmark
                    mp_draw.draw_landmarks(
                        frame, hand, mp_hands.HAND_CONNECTIONS
                    )

                    side = result.multi_handedness[index].classification[0].label
                    side_id = "Kiri" if side == "Left" else "Kanan"
                    up = fingers_up(landmarks)
                    gesture = ""

                    if center:
                        counts["heart"] += 1
                        gesture = "Love 2 tangan"
                    elif is_finger_heart(landmarks, up):
                        counts["heart"] += 1
                        px = (landmarks[4].x + landmarks[8].x) / 2 * w
                        py = (landmarks[4].y + landmarks[8].y) / 2 * h
                        heart_points.append((px, py, 2))
                        big_points.append((px, py))
                        gesture = "Love"
                    elif is_thumb_down(landmarks, up):
                        counts["rain"] += 1
                        gesture = "Jempol bawah"
                    elif is_rock(landmarks, up):
                        counts["disco"] += 1
                        gesture = "Metal"

                    x = int(landmarks[0].x * w)
                    y = int(landmarks[0].y * h)
                    text = f"{side_id}: {sum(up)} jari"
                    if gesture:
                        text += f" | {gesture}"
                    cv2.putText(
                        frame,
                        text,
                        (int(x - 60 * scale), int(y + 40 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6 * scale,
                        (0, 255, 0),
                        max(1, round(1.5 * scale)),
                    )
                    names = [
                        FINGER_NAMES[pos]
                        for pos, is_up in enumerate(up)
                        if is_up
                    ]
                    cv2.putText(
                        frame,
                        ", ".join(names),
                        (int(x - 60 * scale), int(y + 65 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45 * scale,
                        (255, 255, 0),
                        1,
                    )

                if center:
                    cx, cy = center[0] * w, center[1] * h
                    heart_points.append((cx, cy, 4))
                    big_points.append((cx, cy))

            for effect, count in counts.items():
                if count > 0:
                    self.last_seen[effect] = now
                    self.power[effect] = min(2, count)

            mask = None
            if (
                now - self.last_seen["disco"] < HOLD_TIME
                or self.disco.intensity > 0.05
            ):
                mask = self.selfie.process(rgb).segmentation_mask

            frame = self.rain.update_draw(
                frame,
                now - self.last_seen["rain"] < HOLD_TIME,
                self.power["rain"],
                now,
            )
            frame = self.disco.update_draw(
                frame,
                now - self.last_seen["disco"] < HOLD_TIME,
                self.power["disco"],
                mask,
                now,
            )

            self.spawn_tick += 1
            if (
                self.spawn_tick % HEART_SPAWN_EVERY == 0
                and len(self.hearts.particles) < HEART_MAX_PARTICLES
            ):
                for x, y, count in heart_points:
                    self.hearts.spawn(x, y, count, scale)
            self.hearts.update_draw(frame, big_points, scale, now)

            cv2.putText(
                frame,
                "Jempol bawah=Hujan+Petir | Love=Spam love | Metal=Disko+Laser",
                (10, int(h - 38 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * scale,
                (255, 255, 255),
                max(1, round(1.5 * scale)),
            )
            cv2.putText(
                frame,
                "Izinkan akses kamera browser untuk mulai",
                (10, int(h - 14 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45 * scale,
                (200, 200, 200),
                1,
            )
            return av.VideoFrame.from_ndarray(frame, format="bgr24")


def main():
    st.set_page_config(page_title="Hand Effects", page_icon="✨")
    st.title("✨ Hand Effects")
    st.write(
        "Gunakan gestur tangan untuk memicu efek hujan, hati, dan disko. "
        "Tekan **START** lalu izinkan akses kamera."
    )
    st.caption(
        "Untuk akses kamera di internet, aplikasi harus dibuka lewat HTTPS. "
        "Jika video tidak tersambung di jaringan tertentu, server TURN mungkin diperlukan."
    )

    if "hand_effects_processor" not in st.session_state:
        st.session_state.hand_effects_processor = HandEffectsProcessor()

    processor = st.session_state.hand_effects_processor
    webrtc_streamer(
        key="hand-effects",
        video_frame_callback=processor.process,
        on_video_ended=processor.close,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
    )


if __name__ == "__main__":
    main()
