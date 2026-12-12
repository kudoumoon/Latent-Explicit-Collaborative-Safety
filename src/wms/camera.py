"""RGB-D capture and camera transforms without simulator geometry metadata."""
import numpy as np
import pybullet as p


def capture(client, eye, target, width=320, height=240, fov=70, near=0.1, far=20):
    up = [0, 0, 1]
    view = p.computeViewMatrix(eye, target, up)
    proj = p.computeProjectionMatrixFOV(fov, width / height, near, far)
    frame = p.getCameraImage(width, height, viewMatrix=view, projectionMatrix=proj,
                             renderer=p.ER_TINY_RENDERER, physicsClientId=client)
    rgb = np.asarray(frame[2], dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    buffer = np.asarray(frame[3], dtype=np.float64).reshape(height, width)
    depth = near * far / (far - (far - near) * buffer)
    valid = buffer < 1 - 1e-6
    focal = height / (2 * np.tan(np.deg2rad(fov) / 2))
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    camera_to_world = np.linalg.inv(np.asarray(view).reshape(4, 4, order="F"))
    return {"rgb": rgb, "depth": depth, "valid": valid, "K": k,
            "camera_to_world": camera_to_world, "eye": np.asarray(eye, dtype=float),
            "view": view, "projection": proj}


def backproject(frame, stride=4):
    """Return observed world surface points and their sampled RGB colors."""
    if stride < 1:
        raise ValueError("stride must be positive")
    height, width = frame["depth"].shape
    yy, xx = np.mgrid[0:height:stride, 0:width:stride]
    yy, xx = yy.ravel(), xx.ravel()
    mask = frame["valid"][yy, xx]
    u, v = xx[mask], yy[mask]
    z = frame["depth"][v, u]
    k = frame["K"]
    x = (u - k[0, 2]) * z / k[0, 0]
    y = (v - k[1, 2]) * z / k[1, 1]
    # OpenGL camera axes are right, up, backward; image v grows down.
    gl = np.stack([x, -y, -z, np.ones_like(z)], axis=1)
    world = (frame["camera_to_world"] @ gl.T).T[:, :3]
    return {"points": world, "colors": frame["rgb"][v, u], "pixels": np.stack([u, v], axis=1),
            "axial_depth": z}


def color_labels(colors):
    """Observable color markers, used only for controlled object association."""
    rgb = colors.astype(float)
    red = (rgb[:, 0] > 1.5 * rgb[:, 1]) & (rgb[:, 0] > 1.5 * rgb[:, 2])
    blue = (rgb[:, 2] > 1.3 * rgb[:, 0]) & (rgb[:, 2] > 1.2 * rgb[:, 1])
    green = (rgb[:, 1] > 1.4 * rgb[:, 0]) & (rgb[:, 1] > 1.2 * rgb[:, 2])
    labels = np.full(len(rgb), "other", dtype="<U10")
    labels[red] = "wall"
    labels[blue] = "block"
    labels[green] = "thin_wall"
    return labels
