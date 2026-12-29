"""NoPeBench workload arithmetic and optional metadata-only manifest verification.

Reads no video, model, episode outcomes, labels or evaluator predictions.
The scenario is a planning exercise. It does not reserve or launch anything.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

PINS = {
    "scenes_train": "27b91fa358c1232e48ef6baad6d1f104a5325232adb107f5da2c1f055282dfba",
    "scenes_val": "a1a5d060e16c4d8545db2a53903c80e5014ea50634c842c46fc5b26a6aeb2af7",
    "scenes_benchmark": "de341a920ecd6b8f76860bb8415366b2eace70fe2ff1bab085fb35c7e280be58",
    "task1_routes": "6320790a562f2f2d88e801dd8564cefaab2c043ae4702d9f673f4a2d0d567256",
    "task2_routes": "6320790a562f2f2d88e801dd8564cefaab2c043ae4702d9f673f4a2d0d567256",
    "task2_open_routes": "a45be2c0ac25cd8bd6e26e32cc209b10be6a186a70a15f36360f32a5d8dea432",
    "task3_dynamic_first_person": "288d4c6fa9d376760d1a2141f9f14dc52f25e2d7fd9814c5fc0e1ac40633062c",
    "task3_dynamic_third_person": "f6b8365b93e9ca98435ea9c093b80c2665885dd50ab5dbfdc042174e174d73ee",
    "task3_static_first_person": "cd8a87bd1e6fcf884464030ccb1d63fa411bf40d78301ab6fba99d5bc45f3ab4",
    "task3_static_third_person": "3a6fac0acaf6a70bfecc8ec2a8bcf38c82077808ec5e61be19275d30942b55a7",
}
HY = "f989252a720a6ec306fce786ab3a13735c6f5a768d81bc396599013a350ce906"
COUNTS = dict(training=44, validation=8, benchmark=33, decision=100, obstacles=100,
              open_paths=50, obstacle_scenes=32, open_scenes=14, shared_scenes=13,
              image_static=81, image_dynamic=50)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metadata(root):
    result = {}
    for key, pin in PINS.items():
        path = root/(key+".txt")
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == pin, "different manifest revision: "+key)
        lines = raw.decode().splitlines()
        require(all(lines) and len(set(lines)) == len(lines), "blank or duplicate ID")
        result[key] = set(lines)
    return census(result)


def census(ids):
    train, val, test = (ids["scenes_"+k] for k in ("train", "val", "benchmark"))
    require(not (train & val or val & test or train & test), "split overlap")
    rows, obstacle, free = (ids[k] for k in ("task1_routes", "task2_routes", "task2_open_routes"))
    require(rows == obstacle and not obstacle & free, "route overlap mismatch")
    require(all("__" in x for x in obstacle | free), "unrecognized route name")
    seen, opened = ({x.split("__")[0] for x in cases} for cases in (obstacle, free))
    require(seen | opened == test, "scene grouping requires metadata review")
    pictures = {k: v for k, v in ids.items() if k.startswith("task3_")}
    require(len(set.union(*pictures.values())) == sum(map(len, pictures.values())), "image overlap")
    result = dict(training=len(train), validation=len(val), benchmark=len(test),
                  decision=len(rows), obstacles=len(obstacle), open_paths=len(free),
                  obstacle_scenes=len(seen), open_scenes=len(opened), shared_scenes=len(seen & opened),
                  image_static=sum(len(v) for k, v in pictures.items() if "_static_" in k),
                  image_dynamic=sum(len(v) for k, v in pictures.items() if "_dynamic_" in k))
    require(result == COUNTS, "unexpected panel sizes")
    return result


def hy_blocks(generated_frames, history_blocks):
    """Mirror case_plan integer padding, with the handoff on the 24 fps clock."""
    require(type(history_blocks) is int and history_blocks >= 0 and
            type(generated_frames) is int and generated_frames > 0, "invalid clock")
    before = 16*history_blocks-4 if history_blocks else 0
    latents = (before+generated_frames)//4+1
    latents += -latents % 4
    return latents//4-history_blocks


def plan(systems, seeds, gpu_seconds=None):
    """Count full 5-second HY trajectories without assuming different methods share outputs."""
    require(all(type(n) is int and n > 0 for n in (systems, seeds)), "positive integers only")
    total = COUNTS["obstacles"]+COUNTS["open_paths"]
    runs = systems*seeds*total
    frames = 24*5
    calls = runs*hy_blocks(frames, 1)
    if gpu_seconds is not None:
        require(math.isfinite(gpu_seconds) and gpu_seconds > 0, "invalid per-video time")
    return dict(hy_task2_scenario_only=True, systems=systems, seeds=seeds,
                distinct_routes=total, grouped_scenes=COUNTS["benchmark"],
                rollouts=runs, generated_seconds=5*runs, padded_blocks=calls,
                ordinary_denoising_steps=4*calls, kept_frames_per_video=frames+1,
                uncompressed_rgb8_gib=runs*(frames+1)*480*832*3/2**30,
                assumed_gpu_seconds_per_video=gpu_seconds,
                gpu_hours=None if gpu_seconds is None else runs*gpu_seconds/3600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--hy-adapter", type=Path)
    parser.add_argument("--systems", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--gpu-seconds", type=float,
                        help="Optional measured mean total GPU seconds per video for this mixture")
    args = parser.parse_args()
    if args.hy_adapter is not None:
        require(sha256(args.hy_adapter.read_bytes()).hexdigest() == HY, "different adapter")
    result = dict(manifest_checked=args.manifest is not None, hy_checked=args.hy_adapter is not None,
                  counts=COUNTS if args.manifest is None else metadata(args.manifest),
                  scenario=plan(args.systems, args.seeds, args.gpu_seconds))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
