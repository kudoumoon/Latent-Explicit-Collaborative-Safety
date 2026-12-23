"""E4.55 matched-FOV depth sensor and a frozen V3 replay. No object ID in queries."""
import numpy as np

from wms.directed import DirectedMemory
from wms.spatial import Observation, distances, Body, EPS
from experiments.E4_52_history_binding.protocol import check
from experiments.E4_53_segment import scene

K = np.array([[scene.F/10.4, 0., 39.5], [0., scene.F/8., 29.5], [0., 0., 1.]])
Y, X = np.indices((60, 80))
RX = (X-39.5)/K[0, 0]
RY = (Y-29.5)/K[1, 1]
RAYS = np.stack([RX, -RY, -np.ones_like(RX)], -1)


def sensor(layout, state):
    """Use the same pinhole scene, measuring z at centres of a dedicated 80x60 sensor."""
    rx, ry, ceiling = layout.room
    out = []
    for pose in layout.poses:
        a = pose[0, 0]*RX + pose[0, 2]
        b = pose[1, 0]*RX + pose[1, 2]
        d = np.minimum.reduce([rx/abs(a), (ry-np.sign(b)*pose[1, 3])/abs(b),
                               np.where(RY > 0, 1., 1.-ceiling)/RY])
        for x, y in scene.centers(layout, state)-pose[:2, 3]:
            dot = a*x+b*y
            norm = a*a+b*b
            disc = dot**2-norm*(x*x+y*y-scene.POST**2)
            z = (dot-np.sqrt(np.maximum(0., disc)))/norm
            height = 1.-RY*z
            seen = (disc >= 0) & (z > 0) & (height >= 0) & (height <= layout.height)
            d = np.where(seen & (z < d), z, d)
        out.append(d)
    depth = np.stack(out)
    check(np.isfinite(depth).all() and depth.min() > .05 and depth.max() < 100, "depth")
    return depth


def tile(tick, pixel):
    return (tick-1)//4*100 + pixel//480*10 + pixel%80//8


def block(tile_id):
    check(0 <= tile_id < 300, "illegal source")
    t, i = divmod(tile_id, 100)
    y, x = divmod(i, 10)
    return slice(1+t*4, 5+t*4), slice(y*6, y*6+6), slice(x*8, x*8+8)


def replay(depth, poses):
    memory = DirectedMemory("pose")
    events = []
    for i, pose in enumerate(poses):
        if i:
            memory.commit(str(i), poses[i-1:i+1, :3, 3])
            u = pose[:3, 3]-poses[i-1, :3, 3]
        else:
            u = -pose[:3, 2]
        obs = Observation(i, float(i), depth[i], np.ones_like(depth[i], bool), K, pose,
                          1., 0., "analytic-z-59", True)
        events.append(memory.update(obs, u/np.linalg.norm(u)))
    s = memory.snapshot()
    check(not s.reason and s.tick == 12, "broken memory")
    return s, events


def physical_features(snapshot, path):
    q = snapshot.query("probe", path)
    src = q["source"]
    direct = -1 if src is None or src["tick"] == 0 else tile(src["tick"], src["pixel"])
    result = []
    for kind in ("surface", "free"):
        mem = getattr(snapshot, kind)
        v = mem[mem["t"] > 0]
        xyz = v["p"] if kind == "surface" else v["cell"]*snapshot.config.step
        ids = tile(v["t"], v["pixel"])
        gap = distances(xyz, path, Body.half)-Body.radius
        count = np.bincount(ids, minlength=300)
        best = np.full(300, np.inf)
        np.minimum.at(best, ids, gap)
        result += [np.log1p(count), (count > 0).astype(float), np.where(count > 0, best, 0.),
                   np.log1p(np.bincount(ids[gap <= 0.], minlength=300))]
    return np.stack(result, -1), int(direct), q


def supervision(depth, poses, path):
    """Offline label only, never used by the selector on the held layouts."""
    points = (depth[..., None]*RAYS).reshape(13, -1, 3) @ poses[:, :3, :3].transpose(0, 2, 1)
    points += poses[:, None, :3, 3]
    gap = distances(points.reshape(-1, 3), path, Body.half)-Body.radius
    tiles = gap[4800:].reshape(3, 4, 10, 6, 10, 8).min(axis=(1, 3, 5)).ravel()
    return tiles, gap.min()


def verify(depth, poses, path, tile_id):
    """Read only one selected patch. Independent segment-distance formula."""
    t, y, x = block(tile_id)
    z = depth[t, y, x]
    check(z.shape == (4, 6, 8), "read budget")
    v = path[1]-path[0]
    xyz = (z[..., None]*RAYS[y, x]).reshape(4, 48, 3)
    p = np.einsum("tij,tnj->tni", poses[t, :3, :3], xyz) + poses[t, None, :3, 3]-path[0]
    p -= np.clip((p @ v)/(v @ v), 0., 1.)[..., None]*v
    p[..., 2] = np.maximum(0., abs(p[..., 2])-Body.half)
    return float(np.sqrt(np.square(p).sum(-1).min())-Body.radius)
