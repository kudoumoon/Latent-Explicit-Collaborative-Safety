import json
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

# ==============================
# 1. Experiment configuration
# ==============================

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/E1_static_physics_world"

for folder in ["rgb", "depth", "geometry", "collision"]:
    (OUT / folder).mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT = 640, 480
NEAR, FAR = 0.1, 20.0
EPS = 0.001

client = p.connect(p.DIRECT)
p.resetSimulation()

objects = {}

# ==============================
# 2. Create physical objects
# ==============================

def create_box(name, size, position, color):

    half = [v / 2 for v in size]

    collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half
    )

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half,
        rgbaColor=color
    )

    body = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position
    )

    pos, rotation = p.getBasePositionAndOrientation(body)

    objects[name] = {
        "id": body,
        "position": list(pos),
        "size": size,
        "rotation_xyzw": list(rotation),
        "aabb": p.getAABB(body)
    }

    return body


ground = create_box(
    "ground",
    [12, 8, 0.2],
    [6, 0, -0.1],
    [0.45, 0.48, 0.45, 1]
)

wall = create_box(
    "wall",
    [0.3, 3.2, 3.0],
    [4, 0, 1.5],
    [0.8, 0.25, 0.2, 1]
)

block = create_box(
    "block",
    [1.0, 1.0, 1.0],
    [8, 2, 0.5],
    [0.2, 0.4, 0.8, 1]
)

print("[PASS] Static physical world created")

# ==============================
# 3. Create agent collision body
# ==============================

shape = p.createCollisionShape(
    p.GEOM_CAPSULE,
    radius=0.25,
    height=1.2
)

agent = p.createMultiBody(
    baseMass=1,
    baseCollisionShapeIndex=shape,
    basePosition=[1, 0, 0.85]
)

# No simulation stepping:
# Agent is used as a geometric query body.

# ==============================
# 4. Capture camera observations
# ==============================

eye = [1, 0, 1.4]
target = [5, 0, 1.4]
up = [0, 0, 1]

view = p.computeViewMatrix(
    cameraEyePosition=eye,
    cameraTargetPosition=target,
    cameraUpVector=up
)

projection = p.computeProjectionMatrixFOV(
    fov=70,
    aspect=WIDTH / HEIGHT,
    nearVal=NEAR,
    farVal=FAR
)

image = p.getCameraImage(
    WIDTH,
    HEIGHT,
    viewMatrix=view,
    projectionMatrix=projection,
    renderer=p.ER_TINY_RENDERER
)

rgb = np.asarray(
    image[2], dtype=np.uint8
).reshape(HEIGHT, WIDTH, 4)[:, :, :3]

depth_buffer = np.asarray(
    image[3], dtype=np.float32
).reshape(HEIGHT, WIDTH)

# Convert OpenGL depth buffer
# to metric camera-axis depth.
depth = FAR * NEAR / (
    FAR - (FAR - NEAR) * depth_buffer
)

valid = depth_buffer < 1.0 - 1e-6

assert cv2.imwrite(
    str(OUT / "rgb/frame_000.png"),
    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
)

np.save(OUT / "depth/depth_metric.npy", depth)
np.save(OUT / "depth/valid_mask.npy", valid)

preview = (
    np.clip(depth / FAR, 0, 1) * 255
).astype(np.uint8)

preview = cv2.applyColorMap(
    preview, cv2.COLORMAP_TURBO
)

preview[~valid] = 0

assert cv2.imwrite(
    str(OUT / "depth/depth_preview.png"),
    preview
)

print("[PASS] RGB:", rgb.shape)
print("[PASS] Depth:", depth.shape)

# ==============================
# 5. Save ground-truth geometry
# ==============================

manifest = {
    "source": "simulator_ground_truth",
    "coordinate_system": {
        "x": "forward",
        "y": "lateral",
        "z": "up",
        "unit": "meter"
    },
    "camera": {
        "eye": eye,
        "target": target,
        "up": up,
        "fov": 70,
        "width": WIDTH,
        "height": HEIGHT,
        "near": NEAR,
        "far": FAR,
        "view_matrix_column_major": list(view),
        "projection_matrix_column_major": list(projection)
    },
    "objects": objects
}

with open(OUT / "geometry/scene_gt.json", "w") as f:
    json.dump(manifest, f, indent=4)

print("[PASS] Ground-truth geometry saved")

# ==============================
# 6. Geometric collision query
# ==============================

def signed_clearance(position):

    p.resetBasePositionAndOrientation(
        agent, position, [0, 0, 0, 1]
    )

    distances = []

    # Ground contact is excluded from
    # obstacle penetration evaluation.
    for obstacle in [wall, block]:

        contacts = p.getClosestPoints(
            bodyA=agent,
            bodyB=obstacle,
            distance=20.0
        )

        distances.extend(
            float(c[8]) for c in contacts
        )

    return min(distances) if distances else 20.0


def classify(distance):

    if distance < -EPS:
        return "PENETRATION"

    if abs(distance) <= EPS:
        return "CONTACT"

    return "FREE"


# ==============================
# 7. Test candidate positions
# ==============================

positions = {
    "free_position": [1.0, 0, 0.85],
    "wall_contact": [3.6, 0, 0.85],
    "inside_wall": [4.0, 0, 0.85],
    "past_wall": [5.0, 0, 0.85]
}

results = {}

for name, pos in positions.items():

    distance = signed_clearance(pos)

    results[name] = {
        "position": pos,
        "clearance": distance,
        "status": classify(distance)
    }

# ==============================
# 8. Verify candidate trajectories
# ==============================

def sample_path(waypoints, step=0.02):

    samples = []

    for start, end in zip(
        waypoints[:-1], waypoints[1:]
    ):
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)

        length = np.linalg.norm(end - start)
        n = max(2, int(np.ceil(length / step)) + 1)

        samples.extend(
            np.linspace(start, end, n).tolist()
        )

    return samples


def verify_path(waypoints):

    samples = sample_path(waypoints)

    distances = [
        signed_clearance(pos)
        for pos in samples
    ]

    minimum = min(distances)

    return {
        "sample_count": len(samples),
        "min_clearance": minimum,
        "status": classify(minimum)
    }


results["forward_path"] = verify_path([
    [1, 0, 0.85],
    [5, 0, 0.85]
])

results["detour_path"] = verify_path([
    [1, 0, 0.85],
    [1, 2.5, 0.85],
    [5, 2.5, 0.85]
])

# ==============================
# 9. Save experimental results
# ==============================

with open(OUT / "collision/results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n========== E1 RESULTS ==========")

for name, result in results.items():
    print(name, ":", result["status"])

expected = {
    "free_position": "FREE",
    "wall_contact": "CONTACT",
    "inside_wall": "PENETRATION",
    "past_wall": "FREE",
    "forward_path": "PENETRATION",
    "detour_path": "FREE"
}

p.disconnect()

for name, status in expected.items():
    assert results[name]["status"] == status, (
        name, results[name]["status"], status
    )

print("\nOutput directory:", OUT)
print("[PASS] ALL E1 TESTS PASSED")
