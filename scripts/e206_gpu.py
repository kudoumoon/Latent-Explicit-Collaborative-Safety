"""E2.06 D01 development check. One FP64 batch of center-row XY and range masks."""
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

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"

import numpy as np

EPISODES, T, H, W = 12, 16, 72, 96
LIMIT = 256 * 2**20
MIN_FREE_MIB = 4096
TOL = 1e-9
CX = 48.
RADII = (1.25, 2.25, 3.)
SEGMENT = 1.
MASKS = ("r1.25", "r2.25", "r3", "action")


def now():
    return datetime.now(timezone.utc).isoformat()


def command(*args):
    return subprocess.check_output(args, text=True, timeout=5).strip()


def guard_gpu(meta, key):
    fields = "index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu"
    raw = command("nvidia-smi", "-i", "1", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
    gpu = meta[key] = dict(zip(fields.split(","), raw.split(", "), strict=True))
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if (gpu["index"] != "1" or gpu["uuid"] != visible or not visible.startswith("GPU-")
            or visible != meta["env"]["CUDA_VISIBLE_DEVICES"]):
        raise RuntimeError("only the full physical GPU 1 UUID may be visible")
    if int(gpu["memory.free"]) <= MIN_FREE_MIB:
        raise RuntimeError("physical GPU 1 has <= 4096 MiB free")


def load_dev(root, hashes):
    paths = sorted((root / "raw").glob("*/frames.npz"))
    if len(paths) != EPISODES:
        raise ValueError(f"expected {EPISODES} D01 episodes, found {len(paths)}")
    batches = []
    for path in paths:
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            depth, valid, k, cam, eye = (data[x] for x in ("depth", "valid", "K", "camera_to_world", "eye"))
        if (depth.shape != (T, H, W) or depth.dtype != np.float64 or valid.shape != depth.shape
                or valid.dtype != np.bool_ or cam.shape != (T, 4, 4) or eye.shape != (T, 3)
                or k.shape != (T, 3, 3) or not (k[:, 0, 2] == 47.5).all()):
            raise ValueError(f"unexpected D01 data or original cx in {path}")
        z, mask = depth[:, H // 2], valid[:, H // 2]
        if (not all(np.isfinite(a).all() for a in (z[mask], k, cam, eye))
                or (z[mask] <= 0).any() or (k[:, (0, 1), (0, 1)] <= 0).any()):
            raise ValueError(f"invalid center-row geometry in {path}")
        batches.append((np.where(mask, z, 0.), mask, k, cam, eye))
    batch = [np.concatenate(values, dtype=bool if i == 1 else np.float64)
             for i, values in enumerate(zip(*batches))]
    return [p.parent.name for p in paths], batch


def boundary_probes():
    """Independent inclusive answers in MASKS order, one ULP to either side."""
    points, expected = [], []
    for radius, axis, inside, outside in (
        (1.25, lambda d: (-d, 0.), "1111", "0110"),
        (2.25, lambda d: (-d, 0.), "0110", "0010"),
        (3., lambda d: (-d, 0.), "0010", "0000"),
        (1.25, lambda d: (.5, d), "0111", "0110"),
        (2.25, lambda d: (d, 0.), "0111", "0010"),
    ):
        for d in (np.nextafter(radius, 0.), radius, np.nextafter(radius, np.inf)):
            points.append(axis(d))
            expected.append([bit == "1" for bit in (inside if d <= radius else outside)])
    return np.array(points), np.array(expected)


def reference(batch, probes):
    z, valid, k, cam, eye = batch
    # OpenGL local axes are right, up and backward. Only the horizontal cx changes.
    x = (np.arange(W) - CX) * z / k[:, 0, :1]
    y = (k[:, 1, 2:3] - H // 2) * z / k[:, 1, 1:2]
    local = np.stack((x, y, -z, np.ones_like(z)), axis=-1)
    xy = np.einsum("bij,bwj->bwi", cam[:, :2], local)

    def select(delta):
        distance = np.linalg.norm(delta, axis=-1)
        fixed = [distance <= r for r in RADII]
        nearest = np.zeros_like(delta)
        nearest[..., 0] = np.clip(delta[..., 0], 0., SEGMENT)
        action = fixed[0] | (np.linalg.norm(delta - nearest, axis=-1) <= RADII[0])
        return np.stack([*fixed, action], axis=-1)

    masks = select(xy - eye[:, None, :2]) & valid[..., None]
    return xy, masks, select(probes)


def cuda_batch(torch, batch, probes):
    z, valid, k, cam, eye = (torch.as_tensor(a, device="cuda") for a in batch)
    u = torch.arange(W, dtype=torch.float64, device="cuda")
    right = (u - CX) / k[:, 0, :1]
    up = (k[:, 1, 2:3] - H // 2) / k[:, 1, 1:2]
    rays = (right[..., None] * cam[:, None, :2, 0] + up[..., None] * cam[:, None, :2, 1]
            - cam[:, None, :2, 2])
    xy = cam[:, None, :2, 3] + z[..., None] * rays

    def select(delta):
        dx, dy = delta.unbind(-1)
        squared = dx.square() + dy.square()
        fixed = [squared <= r * r for r in RADII]
        # Distance to the closed interval [0, 1] along world +x.
        offset = torch.maximum(-dx, dx - SEGMENT).clamp_min(0.)
        action = fixed[0] | (offset.square() + dy.square() <= RADII[0] ** 2)
        return torch.stack([*fixed, action], dim=-1)

    masks = select(xy - eye[:, None, :2]) & valid[..., None]
    probe_masks = select(torch.as_tensor(probes, device="cuda"))
    return [a.cpu().numpy() for a in (xy, masks, probe_masks)]


def compare(out, meta, names, valid, cpu, gpu, probes, expected):
    xy, kept, answers = cpu
    xy2, kept2, answers2 = gpu
    errors = np.abs(xy - xy2).max(axis=-1)
    mismatches = kept != kept2
    bad_columns = ~(errors <= TOL) | mismatches.any(axis=-1)
    failed = bad_columns.any(axis=-1)
    wrong = ((answers != expected) | (answers2 != expected)).any(axis=-1)
    meta["thresholds"] = dict(delta_xy_m=probes.tolist(), expected=expected.tolist(),
                              cpu=answers.tolist(), cuda=answers2.tolist())

    def counts(index):
        def total(mask):
            return dict(zip(MASKS, mask[index].reshape(-1, len(MASKS)).sum(axis=0).tolist(), strict=True))
        error = float(errors[index].max())
        return dict(valid_points=int(valid[index].sum()), cpu_kept=total(kept), cuda_kept=total(kept2),
                    mask_mismatches=total(mismatches), max_xy_error_m=error if np.isfinite(error) else None)

    meta["metrics"] = dict(frames=len(valid), failed_frames=int(failed.sum()), threshold_probes=len(probes),
                           threshold_failures=int(wrong.sum()), **counts(slice(None)))
    if wrong.any():
        meta["failures"].append("threshold probe mismatch")
    if not valid.any():
        meta["failures"].append("no valid center-row observations")
    with (out / "frames.jsonl").open("x") as log:
        for i in range(len(valid)):
            episode, t = names[i // T], i % T
            row = counts(i)
            row.update(episode=episode, t=t, case=f"{episode}/{t}", valid=row.pop("valid_points"),
                       passed=not failed[i])
            if not row["passed"]:
                meta["failures"].append(row["case"])
                row["failed_columns"] = np.flatnonzero(bad_columns[i]).tolist()
            print(json.dumps(row, allow_nan=False), file=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path, help="D01 directory containing raw/*/frames.npz")
    args = parser.parse_args()
    start = time.monotonic()
    out = Path("outputs/E2_06_gpu_dev") / datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    meta = dict(start=now(), pid=os.getpid(), python=platform.python_version(), numpy=np.__version__,
                command=[sys.executable, *sys.argv], status="started", failures=[], inputs={},
                env={k: os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES", *THREADS)},
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                config=dict(shape=[EPISODES, T, H, W], row=H // 2, original_cx=47.5, cx=CX, dtype="float64",
                            masks=MASKS, radii_xy_m=RADII, segment_delta_xy_m=[SEGMENT, 0.],
                            origin="current eye", action_radius_m=RADII[0], tolerance_m=TOL,
                            min_free_mib_exclusive=MIN_FREE_MIB, reserve_limit_bytes=LIMIT,
                            batches=1, seed=None, weights=None))

    def save():
        (out / "job.json").write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")

    save()
    try:
        meta["git_status"] = command("git", "--no-optional-locks", "status", "--short", "--branch")
        meta["commit"] = command("git", "rev-parse", "HEAD")
        names, batch = load_dev(args.dev, meta["inputs"])
        probes, expected = boundary_probes()
        before = time.monotonic()
        cpu = reference(batch, probes)
        meta["numpy_s"] = time.monotonic() - before
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        meta.update(torch=torch.__version__, cuda=torch.version.cuda)
        guard_gpu(meta, "gpu_start")
        save()
        if torch.cuda.device_count() != 1:
            raise RuntimeError("expected one visible CUDA device")
        props = torch.cuda.get_device_properties(0)
        meta["torch_uuid"] = str(props.uuid)
        if str(props.uuid).removeprefix("GPU-") != meta["gpu_start"]["uuid"][4:]:
            raise RuntimeError("CUDA UUID mismatch")
        if torch.cuda.get_allocator_backend() != "native" or os.getenv("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1":
            raise RuntimeError("native caching allocator required for reservation cap")
        torch.cuda.set_per_process_memory_fraction(LIMIT / props.total_memory, device=0)
        meta["free_bytes"] = torch.cuda.mem_get_info(0)[0]
        if meta["free_bytes"] <= MIN_FREE_MIB * 2**20:
            raise RuntimeError("free memory <= 4096 MiB after context creation")
        save()
        before = time.monotonic()
        try:
            actual = cuda_batch(torch, batch, probes)
            torch.cuda.synchronize()
        finally:
            meta.update(cuda_batch_with_transfers_s=time.monotonic() - before,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if meta["peak_reserved_bytes"] > LIMIT:
            meta["failures"].append("reservation exceeded")
        compare(out, meta, names, batch[1], cpu, actual, probes, expected)
    except Exception:
        meta["failures"].append(traceback.format_exc())
    finally:
        if "gpu_start" in meta:
            try:
                guard_gpu(meta, "gpu_end")
            except Exception:
                meta["failures"].append(traceback.format_exc())
        meta.update(end=now(), elapsed_s=time.monotonic() - start,
                    status="failed" if meta["failures"] or sys.exc_info()[0] else "verified")
        save()
        public = dict(status=meta["status"], config=meta["config"], script_sha256=meta["script_sha256"],
                      failure_count=len(meta["failures"]), **meta.get("metrics", {}))
        (out / "public.json").write_text(json.dumps(public, allow_nan=False, indent=2) + "\n")
    print(meta["status"], out / "job.json")
    return int(meta["status"] != "verified")


if __name__ == "__main__":
    sys.exit(main())
