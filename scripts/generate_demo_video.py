"""Generate an original synthetic patrol demo MP4 for offline OpenCV testing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_patrol_demo_video(
    output_path: str | Path = "datasets/demo/patrol_demo.mp4",
    num_frames: int = 180,
    fps: float = 24.0,
) -> Path:
    """Create a synthetic 640x360 patrol scene with moving person, forklift, and truck."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640, 360
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out}")

    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), (28, 34, 42), dtype=np.uint8)
            # Draw subtle pavement grid & perimeter markings (neutral gray, ignored by HSV detector)
            cv2.rectangle(frame, (360, 80), (610, 330), (90, 95, 100), 2)
            cv2.line(frame, (315, 40), (315, 340), (110, 110, 110), 2)

            # Person (crimson BGR ~(30, 30, 220)) walks from left into restricted_zone (360..610) & dwells
            px = min(460, 120 + idx * 4)
            py = 170
            cv2.rectangle(frame, (px, py), (px + 28, py + 70), (25, 25, 220), -1)

            # Forklift (amber/yellow BGR ~(20, 195, 235)) approaches person inside mid-clip
            fx = 540 - int(idx * 1.4)
            fy = 185
            cv2.rectangle(frame, (fx, fy), (fx + 65, fy + 45), (20, 195, 235), -1)

            # Truck (cobalt blue BGR ~(215, 95, 25)) crosses main lane bottom
            tx = 60 + idx * 2
            ty = 265
            cv2.rectangle(frame, (tx, ty), (tx + 85, ty + 48), (215, 95, 25), -1)

            writer.write(frame)
    finally:
        writer.release()
    return out


if __name__ == "__main__":
    path = generate_patrol_demo_video()
    print(f"Generated {path}")
