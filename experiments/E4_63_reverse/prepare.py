"""Render the same world and translation with the opposite executed yaw."""
from dataclasses import replace
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import warnings

import numpy as np

from experiments.E4_61_exchange import scene
from experiments.E4_61C_audit.environment import schedule
from experiments.E4_62_conflict.prepare import identity, TRACE, PIN
from experiments.E4_52_history_binding.protocol import check, sha, store


def reverse(cfg):
    angle, approach, radii, view, first = cfg
    old = scene.make(first, radii, view, angle, approach)
    p = old.poses.copy()
    if view != "missing":
        p[5:12, 0, 2] *= -1
        p[5:12, 1, 0] *= -1
        check(p[6, 0, 2] < 0 < old.poses[6, 0, 2], "yaw sign")
    check(np.array_equal(p[:, :, 3], old.poses[:, :, 3]) and
          np.allclose(p[[0, -1]], old.poses[[0, -1]], atol=1e-14, rtol=0) and
          np.max(abs(np.linalg.det(p[:, :3, :3])-1)) < 1.e-12, "rotation")
    return replace(old, poses=p)


def camera(world, view):
    from scipy.spatial.transform import Rotation
    import world_models.hy_worldplay as hy

    p = world.poses[::4]
    path = hy.scaled(np.linalg.inv(p[0]) @ p, .4)
    rotations = (np.linalg.inv(path[:-1]) @ path[1:])[:, :3, :3]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        codes = hy.action_labels(path).tolist()
        angles = Rotation.from_matrix(rotations).as_euler("xyz", degrees=True)
    err = float(np.max(abs(Rotation.from_euler("xyz", angles, degrees=True).as_matrix()-rotations)))
    check(codes == ([0, 18, 18, 18] if view == "missing" else [0, 9, 11, 29])
          and err < 1e-12 and all("Gimbal lock" in str(v.message) for v in caught), "camera")
    return dict(codes=codes, error=err, warnings=len(caught))


def render(job):
    out, i, cfg, original = job
    world = reverse(cfg)
    rgb, depth, pose = [np.stack(v) for v in zip(*(scene.observe(world, j) for j in range(13)))]
    uid = identity(rgb, pose, world.axes)
    check((uid == original) == (cfg[3] == "missing"), "direction identity")
    file = out/f"{i}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, rgb=rgb, pose=pose, axes=world.axes)
    return i, uid, sha(file), hashlib.sha256(depth.tobytes()).hexdigest()


def main(out):
    src = Path("docs/goal/E4_62/data/s62prep_receipt.json")
    check(sha(src) == "4c9cfd6a42cab2609cce179e0158c3cef6a52ffdd2e24a17a134a1d4365c10bb", "old")
    key = {i: k for k, g in json.loads(src.read_bytes())["entries"].items() for i in g}
    with gzip.open(TRACE) as f:
        raw = f.read()
    check(hashlib.sha256(raw).hexdigest() == PIN, "original")
    trace = [json.loads(x) for x in raw.splitlines()]
    grid = schedule()
    check(len(trace) == len(grid) == len(key) == 1764 and all(
        trace[i]["number"] == i and trace[i]["settings"] == json.loads(json.dumps(cfg))
        for i, cfg in enumerate(grid)), "cases")
    cameras = {}
    for cfg in grid:
        k = f"{cfg[3]}/{cfg[1]}"
        if k not in cameras:
            cameras[k] = camera(reverse(cfg), cfg[3])
    print("poses", cameras, flush=True)
    files, entries, depth = {}, {}, {}
    with get_context("spawn").Pool(6) as pool:
        for i, uid, digest, dh in pool.imap(render, [(out, i, c, key[i]) for i, c in enumerate(grid)]):
            files[str(i)] = digest
            entries.setdefault(uid, []).append(i)
            depth[str(i)] = dh
            if grid[i][3] == "missing":
                check(dh == trace[i]["depth_sha"], "missing changed")
            if (i+1) % 98 == 0:
                print("verified", i+1, len(entries), flush=True)
    check(len(files) == 1764, "rows")
    store(out/"done.json", dict(direction="reverse", trace=PIN, files=files, entries=entries, depth=depth, cameras=cameras))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
