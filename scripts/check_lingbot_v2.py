"""Check pinned public LingBot V2 files without executing the upstream model.

No network or weight downloads. The byte count covers only the specified assets.
The self-attention estimate excludes all other allocations and is not an admission test.
"""
import argparse
from hashlib import sha1, sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PIN = "9229140bb60bce3b4cebba555045f208d8d0df994b9a185ff1ba1c2b69040a25"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def manifest():
    raw = (ROOT/"configs/backbones/lingbot-v2-1.3b.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "source manifest changed")
    return json.loads(raw)


def forecast(height, width, poses, requested, chunk=4, gpus=1):
    """Official 480*832 area budget, stride 4/8/8, spatial patch 2/2."""
    require(min(height, width, poses, requested, chunk, gpus) > 0 and
            12 % gpus == 0, "invalid shape or sequence parallelism")
    ratio = height / width
    y = int(sqrt(480*832*ratio)//16)
    x = int(sqrt(480*832/ratio)//16)
    used_poses = ((min(poses, requested)-1)//4)*4+1
    latents = ((used_poses-1)//4+1)//chunk*chunk
    require(min(x, y, latents) > 0, "no full chunk")
    frames = (latents-1)*4+1
    return dict(height=y*16, width=x*16, spatial_tokens=y*x, requested=requested,
                available_poses=poses, used_poses=used_poses, latents=latents,
                chunk=chunk, chunks=latents//chunk, effective_frames=frames,
                input_output_aligned=(frames == used_poses == requested),
                self_kv_bytes_per_rank=2*2*30*(12//gpus)*128*y*x*18)


def verify_file(path, spec):
    require(path.is_file() and not path.is_symlink(), "missing or linked: "+path.name)
    n = path.stat().st_size
    require(n == spec["bytes"], "size mismatch "+path.name)
    if "sha256" in spec:
        h = sha256()
        expected = spec["sha256"]
    else:
        # Non-LFS metadata is identified by its Git blob ID at the locked commit.
        h = sha1(f"blob {n}\0".encode())
        expected = spec["git_blob"]
    with path.open("rb") as f:
        while block := f.read(4*1024*1024):
            h.update(block)
    require(h.hexdigest() == expected, "content mismatch "+path.name)
    return n


def verify_weights(root, info):
    verified = 0
    # Upstream resolves shared models at ckpt_dir before trying assets_dir.
    require(not any((root/item).exists() for item in
                    ("google/umt5-xxl", "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth")),
            "checkpoint root would shadow the pinned shared assets")
    for source in info["sources"]:
        folder = root/source["role"]
        if source["role"] == "assets":
            tokens = folder/"google/umt5-xxl"
            require({p.name for p in tokens.glob("*")} ==
                    {Path(p).name for p in source["files"] if p.startswith("google/umt5-xxl/")},
                    "unexpected tokenizer content")
        for name, spec in source["files"].items():
            verified += verify_file(folder/name, spec)
        if source["role"] == "transformers":
            names = set(source["files"])
            index = json.loads((folder/"model.safetensors.index.json").read_bytes())
            require(set(index["weight_map"].values()) == names-{"model.safetensors.index.json"},
                    "incomplete DiT shards")
            require({p.name for p in folder.glob("*.safetensors")} ==
                    set(index["weight_map"].values()) and not (folder/"config.json").exists(),
                    "extra weights or config would change model load")
    return verified


def inspect_source(root, info):
    for name, pin in info["official_source_sha256"].items():
        path = root/name
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == pin, name)
    example = root/"examples/03"
    with Image.open(example/"image.jpg") as im:
        w, h = im.size
        im.verify()
    poses = np.load(example/"poses.npy", allow_pickle=False)
    intrinsics = np.load(example/"intrinsics.npy", allow_pickle=False)
    require(poses.shape == (269, 4, 4) and intrinsics.shape == (269, 4) and
            np.isfinite(poses).all() and np.isfinite(intrinsics).all() and
            np.allclose(poses[:, 3], [0, 0, 0, 1]) and (intrinsics[:, :2] > 0).all(),
            "invalid example 03")
    return dict(input_hw=[h, w], example=forecast(h, w, len(poses), 361),
                first_three_chunks=forecast(h, w, len(poses), 45))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    info = manifest()
    report = inspect_source(args.source, info)
    report.update(source_revision=info["commit"], files=len(info["official_source_sha256"]),
                  expected_asset_bytes=sum(f["bytes"] for s in info["sources"]
                                           for f in s["files"].values()),
                  verified_asset_bytes=(verify_weights(args.weights, info) if args.weights else None),
                  model_execution=False)
    if args.weights:
        name = args.weights.name.lower()
        report["run_fast_selects_1_3b"] = "1.3b" in name or "1p3b" in name
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
