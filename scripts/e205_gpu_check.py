"""One E2.05 dev batch, horizontal geometry only. No simulator, training or policy decisions."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"

import numpy as np

UUID = os.environ["CUDA_VISIBLE_DEVICES"]
LIMIT = 256 * 2**20
EPISODES, T, H, W = 12, 16, 72, 96
YAWS = (-15, 15)
ANGLES = (0, -10, 10, -20, 20)
TOL = 1e-9
PROBES = (-.001000001, -.001, -.000999999, 0., .000999999, .001, .001000001)
EXPECTED = [-1, 0, 0, 0, 0, 0, 1]
STATES = {-1: "PENETRATION", 0: "CONTACT", 1: "FREE", 2: "NO_SURFACE"}


def now():
    return datetime.now(timezone.utc).isoformat()


def command(*args):
    return subprocess.check_output(args, text=True, timeout=5).strip()


def sample_gpu():
    keys = "index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu"
    row = command("nvidia-smi", "-i", UUID, "--query-gpu=" + keys,
                  "--format=csv,noheader,nounits")
    return dict(zip(keys.split(","), row.split(", "), strict=True))


def load_dev(root, hashes):
    paths = sorted((root / "raw").glob("*/frames.npz"))
    if len(paths) != EPISODES:
        raise ValueError(f"expected {EPISODES} episodes, got {len(paths)}")
    batches = []
    for path in paths:
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            depth, valid, k, cam, eye = (data[x] for x in ("depth", "valid", "K", "camera_to_world", "eye"))
        if (depth.shape != (T, H, W) or valid.shape != depth.shape or valid.dtype != np.bool_
                or k.shape != (T, 3, 3) or cam.shape != (T, 4, 4) or eye.shape != (T, 3)):
            raise ValueError(f"unexpected dev input shape or mask type in {path}")
        z, mask = depth[:, H // 2], valid[:, H // 2]
        if (not all(np.isfinite(x).all() for x in (z[mask], k, cam, eye))
                or (z[mask] <= 0).any() or (k[:, (0, 1), (0, 1)] <= 0).any()):
            raise ValueError(f"invalid geometry in {path}")
        batches.append((np.where(mask, z, 0.), mask, k, cam, eye))
    batch = [np.concatenate(x, dtype=bool if i == 1 else np.float64)
             for i, x in enumerate(zip(*batches))]
    return [p.parent.name for p in paths], batch


def reference(z, valid, k, cam, eye):
    # OpenGL axes are right, up and backward. The center row is H//2.
    x = (np.arange(W) - k[:, 0, 2:3]) * z / k[:, 0, :1]
    y = (k[:, 1, 2:3] - H // 2) * z / k[:, 1, 1:2]
    gl = np.stack((x, y, -z, np.ones_like(z)), axis=-1)
    xy = np.einsum("bij,bwj->bwi", cam[:, :2], gl)
    delta = xy - eye[:, None, :2]
    keep = valid & ((delta**2).sum(-1) <= 9.)
    outside = []
    for angle in np.deg2rad(YAWS):
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, -s], [s, c]]) @ cam[:, :2, :3]
        local = np.einsum("bwi,bij->bwj", delta, axes)
        axial = -local[..., 2]
        col = np.rint(k[:, 0, :1] * local[..., 0] / np.maximum(.1, axial) + k[:, 0, 2:3])
        outside.append(keep & ((axial <= .1) | (col < 0) | (col >= W)))
    gaps = []
    for angle in np.deg2rad(ANGLES):
        direction = np.array([np.cos(angle), np.sin(angle)])
        closest = np.clip(xy @ direction, 0., 1.)[..., None] * direction
        distance = np.linalg.norm(xy - closest, axis=-1)
        gaps.append(np.where(keep, distance, np.inf).min(axis=1) - .25)
    gap = np.stack(gaps, axis=1)

    def classify(g):
        return np.select([g < -.001, g > .001], [-1, 1], default=0)

    state = np.where(keep.any(axis=1)[:, None], classify(gap), 2)
    return xy, keep, np.stack(outside, axis=1), gap, state, classify(np.array(PROBES))


def cuda_batch(torch, batch):
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device="cuda")

    z, valid, k, cam, eye = [torch.as_tensor(x, device="cuda") for x in batch]
    u = torch.arange(W, dtype=torch.float64, device="cuda")
    right = (u - k[:, 0, 2:3]) / k[:, 0, :1]
    up = (k[:, 1, 2:3] - H // 2) / k[:, 1, 1:2]
    rays = (right[..., None] * cam[:, None, :2, 0] + up[..., None] * cam[:, None, :2, 1]
            - cam[:, None, :2, 2])
    xy = cam[:, None, :2, 3] + z[..., None] * rays
    dx, dy = (xy - eye[:, None, :2]).unbind(-1)
    keep = valid & (dx.square() + dy.square() <= 9.)
    # Inverse rotation of the world vector instead of rotating the camera axes.
    yaw = torch.deg2rad(tensor(YAWS))[:, None]
    a = dx[:, None] * yaw.cos() + dy[:, None] * yaw.sin()
    b = dy[:, None] * yaw.cos() - dx[:, None] * yaw.sin()
    lateral = a * cam[:, None, 0, :1] + b * cam[:, None, 1, :1]
    axial = -a * cam[:, None, 0, 2:3] - b * cam[:, None, 1, 2:3]
    col = (lateral * k[:, None, 0, :1] / axial.clamp_min(.1) + k[:, None, 0, 2:3]).round()
    outside = keep[:, None] & ~((axial > .1) & (col >= 0) & (col < W))

    angle = torch.deg2rad(tensor(ANGLES))[:, None]
    x, y = xy[:, None].unbind(-1)
    t = (x * angle.cos() + y * angle.sin()).clamp(0., 1.)
    dist = torch.hypot(x - t * angle.cos(), y - t * angle.sin())
    gap = dist.masked_fill(~keep[:, None], torch.inf).amin(-1) - .25

    def classify(g):
        return (g > .001).long() - (g < -.001).long()

    state = classify(gap).masked_fill(~keep.any(1)[:, None], 2)
    return [x.cpu().numpy() for x in (xy, keep, outside, gap, state, classify(tensor(PROBES)))]


def compare(out, meta, names, valid, cpu, gpu):
    xy, keep, outside, gap, state, probes = cpu
    xy2, keep2, outside2, gap2, state2, probes2 = gpu
    meta["thresholds"] = dict(gaps_m=PROBES, expected=EXPECTED, cpu=probes.tolist(), cuda=probes2.tolist())
    failures = meta["failures"]
    if probes.tolist() != EXPECTED or probes2.tolist() != EXPECTED:
        failures.append("threshold classification")
    if not keep.any():
        failures.append("no in-range points across the batch")
    error = np.abs(xy - xy2).max(-1)
    finite = np.isfinite(gap) & np.isfinite(gap2)
    empty = (state == 2) & (state2 == 2) & np.isposinf(gap) & np.isposinf(gap2)
    gap_error = np.zeros_like(gap)
    np.subtract(gap, gap2, out=gap_error, where=finite)
    gap_error = np.abs(gap_error)
    bad = (state != state2) | (~finite & ~empty) | (gap_error > TOL)
    mask_diff = (keep != keep2).sum(-1)
    yaw_diff = (outside != outside2).sum(-1)
    meta.update(frames=len(valid), valid_points=int(valid.sum()), retained=int(keep.sum()),
                range_mismatches=int(mask_diff.sum()), yaw_mismatches=int(yaw_diff.sum()),
                state_mismatches=int((state != state2).sum()), finite_gaps=int(finite.sum()),
                max_gap_error_m=float(gap_error.max()), max_xy_error_m=float(error.max()))

    def readable(values):
        return [float(x) if np.isfinite(x) else str(x) for x in values]

    with (out / "frames.jsonl").open("w") as log:
        for i in range(len(valid)):
            case = f"{names[i // T]}/{i % T}"
            passed = bool(np.all(error[i] <= TOL) and not mask_diff[i]
                          and not yaw_diff[i].any() and not bad[i].any())
            if not passed:
                failures.append(case)
            row = dict(case=case, passed=passed, valid=int(valid[i].sum()), retained=int(keep[i].sum()),
                       xy_error_m=readable([error[i].max()])[0], range_diff=int(mask_diff[i]),
                       outside=outside[i].sum(-1).tolist(), yaw_diff=yaw_diff[i].tolist(),
                       cpu_gap_m=readable(gap[i]), cuda_gap_m=readable(gap2[i]),
                       cpu_state=[STATES[x] for x in state[i]], cuda_state=[STATES[x] for x in state2[i]])
            print(json.dumps(row, allow_nan=False), file=log)
    if not np.isfinite(error).all():
        meta["max_xy_error_m"] = "nonfinite"
        failures.append("nonfinite xy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    out = Path("outputs/E2_05_gpu_dev") / datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    meta = dict(start=now(), pid=os.getpid(), python=platform.python_version(), numpy=np.__version__,
                command=[sys.executable, *sys.argv], status="started", failures=[], inputs={},
                env={k: os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES", *THREADS)},
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                config=dict(shape=[EPISODES, T, H, W], angles_deg=ANGLES, yaw_deg=YAWS,
                            segment_m=1., origin_xy=[0., 0.], range_xy_m=3., radius_m=.25,
                            contact_m=.001, tolerance_m=TOL, state_codes=STATES,
                            reserve_limit_bytes=LIMIT, batches=1, seed=None, weights=None))

    def save():
        (out / "job.json").write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")

    save()
    try:
        meta["git_status"] = command("git", "status", "--short", "--branch")
        meta["commit"] = command("git", "rev-parse", "HEAD")
        if os.getenv("CUDA_VISIBLE_DEVICES") != UUID:
            raise RuntimeError("only the authorized physical GPU 1 UUID may be visible")
        names, batch = load_dev(args.dev, meta["inputs"])
        before = time.monotonic()
        cpu = reference(*batch)
        meta["numpy_s"] = time.monotonic() - before
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        meta.update(torch=torch.__version__, cuda=torch.version.cuda)
        gpu = meta["gpu_start"] = sample_gpu()
        save()
        if gpu["uuid"] != UUID or gpu["index"] != "1" or int(gpu["memory.free"]) <= 4096:
            raise RuntimeError("GPU identity mismatch or free memory <= 4096 MiB")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("expected one visible CUDA device")
        props = torch.cuda.get_device_properties("cuda")
        meta["torch_uuid"] = str(props.uuid)
        if str(props.uuid).removeprefix("GPU-") != UUID[4:]:
            raise RuntimeError("CUDA UUID mismatch")
        if torch.cuda.get_allocator_backend() != "native" or os.getenv("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1":
            raise RuntimeError("native caching allocator required for reservation cap")
        torch.cuda.set_per_process_memory_fraction(LIMIT / props.total_memory)
        meta["free_bytes"] = torch.cuda.mem_get_info()[0]
        if meta["free_bytes"] <= 4 * 2**30:
            raise RuntimeError("free memory <= 4 GiB after context creation")
        save()
        before = time.monotonic()
        try:
            actual = cuda_batch(torch, batch)
            torch.cuda.synchronize()
        finally:
            meta.update(cuda_batch_with_transfers_s=time.monotonic() - before,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if meta["peak_reserved_bytes"] > LIMIT:
            meta["failures"].append("reservation exceeded")
        compare(out, meta, names, batch[1], cpu, actual)
    except Exception:
        meta["failures"].append(traceback.format_exc())
    finally:
        if "gpu_start" in meta:
            try:
                meta["gpu_end"] = sample_gpu()
            except Exception:
                meta["failures"].append(traceback.format_exc())
        meta.update(end=now(), elapsed_s=time.monotonic() - start,
                    status="failed" if meta["failures"] or sys.exc_info()[0] else "verified")
        save()
    print(meta["status"], out / "job.json")
    return int(bool(meta["failures"]))


if __name__ == "__main__":
    sys.exit(main())
