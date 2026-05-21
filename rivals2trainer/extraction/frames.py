import base64
from dataclasses import dataclass

import cv2


@dataclass
class FrameData:
    timestamp_sec: float
    frame_index: int
    image_b64: str
    image_media_type: str = "image/jpeg"


def extract_frames(
    video_path: str,
    sample_rate_fps: float = 1.0,
    max_dimension: int = 1280,
    jpeg_quality: int = 85,
) -> list[FrameData]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 30.0

    step = max(1, int(source_fps / sample_rate_fps))
    frames: list[FrameData] = []
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % step == 0:
            h, w = frame.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            success, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if success:
                frames.append(FrameData(
                    timestamp_sec=frame_index / source_fps,
                    frame_index=frame_index,
                    image_b64=base64.b64encode(buf.tobytes()).decode("utf-8"),
                ))

        frame_index += 1

    cap.release()
    return frames
