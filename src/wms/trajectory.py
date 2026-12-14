"""Predicted planar candidate motion under a fixed unicycle command model."""
import numpy as np


def predict(start_xyz, heading_rad, speed_mps, yaw_rate_rps, duration_s, dt_s=0.05):
    if duration_s <= 0 or dt_s <= 0 or speed_mps < 0:
        raise ValueError("invalid motion parameters")
    times = np.linspace(0, duration_s, max(2, int(np.ceil(duration_s / dt_s)) + 1))
    start = np.asarray(start_xyz, dtype=float)
    path = []
    for t in times:
        if abs(yaw_rate_rps) < 1e-12:
            dx, dy = speed_mps * t * np.cos(heading_rad), speed_mps * t * np.sin(heading_rad)
        else:
            theta = heading_rad + yaw_rate_rps * t
            dx = speed_mps * (np.sin(theta) - np.sin(heading_rad)) / yaw_rate_rps
            dy = speed_mps * (np.cos(heading_rad) - np.cos(theta)) / yaw_rate_rps
        path.append((start + [dx, dy, 0]).tolist())
    return path
