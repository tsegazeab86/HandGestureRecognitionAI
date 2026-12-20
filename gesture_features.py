"""Feature extraction shared by data collection and inference."""
import numpy as np


def extract_features(hand, hand_label="Right"):
    """Convert 21 MediaPipe landmarks into a normalized 63-value vector.

    Translation is removed by moving the wrist to (0, 0, 0), scale is normalized
    using the wrist-to-middle-MCP distance, and left hands are horizontally
    mirrored into a common coordinate convention.
    """
    points = np.asarray(
        [(point.x, point.y, point.z) for point in hand],
        dtype=np.float32,
    )

    if points.shape != (21, 3):
        raise ValueError(f"Expected 21 hand landmarks, got shape {points.shape}")

    points = points - points[0]
    scale = float(np.linalg.norm(points[9]))
    if scale < 1e-6:
        return None

    points = points / scale

    # Normalize left/right orientation so both hands use a similar x direction.
    if str(hand_label).lower() == "left":
        points[:, 0] *= -1.0

    return points.reshape(63).astype(np.float32)
