"""Recover both frozen normalizations, validate on old rows and read new inputs."""
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.features import local, times, masks
from experiments.E4_53_segment.scene import K
from experiments.E4_53_segment.audit import decode
from experiments.E4_54_phase.project import save
from experiments.E4_56_flow.gradients import frozen
from experiments.E4_56_flow.manifest import histories, PILOT, PILOT_H, PILOT_Z
from experiments.E4_59_recheck.prepare import aggregate
from experiments.E4_61_exchange import scene
from experiments.E4_61C_audit.factor import load, FITS
from experiments.E4_61C_audit.replay import forward
from .capture import routes

VARIANTS = ("Context", "AV", "shift", "other", "plain")


def cameras():
    import world_models.hy_worldplay as hy
    result = {}
    for distance in (1.25, 1.65):
        for view in ("turn", "occlusion", "missing"):
            world = scene.make((.4, .6), (.008, .04), view, 30, distance)
            p = world.poses[::4]
            path = hy.scaled(np.linalg.inv(p[0]) @ p, .4)
            rel = np.linalg.inv(path[:-1]) @ path[1:]
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                euler = Rotation.from_matrix(rel[:, :3, :3]).as_euler("xyz", degrees=True)
                codes = hy.action_labels(path).tolist()
            back = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
            err = float(np.abs(back-rel[:, :3, :3]).max())
            expected = [0, 18, 18, 18] if view == "missing" else [0, 9, 10, 37]
            check(err < 1.e-12 and codes == expected and
                  all("Gimbal lock" in str(v.message) for v in observed), "pose labels")
            result[f"{view}/{distance}"] = dict(codes=codes, euler=euler.tolist(), error=err,
                                               warnings=len(observed))
    return result


def readers(previous):
    check(sha(previous/"weights.pt") == FITS, "original parameters")
    source = torch.load(previous/"weights.pt", map_location="cpu", weights_only=True)
    return {(k, i): ({n: v.numpy() for n, v in state["model"].items()},
                     [v.numpy() for v in state["norm"]], state["train"].numpy())
            for k in ("Context", "AV") for i in range(6) for state in (source[k+str(i)],)}


def apply(reader, mode, h, window, pair):
    p, (mu, rms, m, s), _ = reader
    a = (h-mu)/rms
    if mode == "Context":
        return forward(mode, p, a, None)
    b = pair[int(mode == "shift")]
    if mode == "other":
        b = b[np.arange(len(h)) ^ 1]
    x = (np.concatenate([window, b], -1)-m)/s
    if mode == "plain":
        x[..., 1:] = 0.
    return forward("AV", p, a, x)


def normalize(out, older, jobs, base, archive, previous):
    poses = cameras()
    print("poses", poses, flush=True)
    ids, fields, _, audit = frozen(older, jobs)
    field = fields[0]
    check(field.train.shape == (1152, 24576), "original training scope")
    index, _, (h, window, pair), targets = load(base, archive, previous)
    order = [ids.index(r["uid"]) for r in index]
    restored = field.test.reshape(432, 6, -1)[order].reshape(h.shape)
    diff = float(abs(restored-h).max())
    check(diff < 1.e-10, "test0")
    pack, _, source, idx, meta, _, _ = histories(jobs, "warp")
    file = pack/(PILOT+".npz")
    check(sha(file) == idx["entries"][PILOT], "pilot")
    with np.load(file) as f:
        x = dict(f)
    row, hidden, _ = decode(source, PILOT, idx, meta, x)
    check(row["hidden"] == PILOT_H and row["vae"] == PILOT_Z, "old B33 and Z")
    end = x["commands"][:, 0, -1, :2, 3]-x["pose"][-1, :2, 3]
    axes = end/.8
    check(np.allclose(np.linalg.norm(axes, axis=1), 1.), "pilot direction")
    weights, _ = masks(x["pose"], K, routes(axes))
    vec = local(times(weights), hidden.double().numpy().reshape(4, 1560, 2048))
    raw = times(weights).sum(3).reshape(4, 6, 1560).transpose(1, 0, 2).reshape(6, 6240)
    test_window = aggregate(raw).reshape(2, 3, 300, 1)
    test_window[:, 1:] = np.diff(test_window, axis=1)
    start = order.index(ids.index(PILOT))*2
    audit["window"] = float(abs(test_window-window[start:start+2]).max())
    audit["pilot"] = float(abs((vec-field.mean)/field.scale-h[start:start+2]).max())
    check(max(audit.values()) < 1.e-8, "pilot transform")
    folds = targets[0]
    models = readers(previous)
    with np.load(previous/"risk.npz") as prob, np.load(previous/"location.npz") as loc:
        for f in range(6):
            test = np.flatnonzero(folds == f)
            for k in ("AV", "Context"):
                weights = models[k, f]
                check(np.array_equal(weights[-1], np.flatnonzero(folds != f)), "fold")
                p, a = apply(weights, k, restored[test], window[test], pair[:, test])
                audit[k+str(f)] = float(abs(p-prob[k][test]).max())
                if k == "AV":
                    audit["location"+str(f)] = float(abs(a-loc[k][test]).max())
                    check(np.array_equal(a.argmax(2), loc[k][test].argmax(2)), "address")
    check(all(x < 1.e-8 for x in audit.values()), "prediction replay")
    pin = save(out/"basis.npz", dict(mean=field.mean, scale=np.asarray(field.scale)))
    store(out/"done.json", dict(basis=pin, test0=diff, errors=audit, poses=poses, model=FITS))
