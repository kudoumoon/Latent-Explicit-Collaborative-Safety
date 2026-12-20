"""E4.50 causal history write. Pilot and formal data never share outputs."""
import gc
from hashlib import sha256
import os
from pathlib import Path
import shutil
import sys

import torch

from experiments.E4_01_dit.run import DT, OUT, digest, initialize, log, require
from experiments.E4_15_revisit import run as old
from experiments.E4_27_binding.worker import staged_text, streamed_load
from experiments.E4_29_increment.run import digest as checksum, write
from experiments.E4_30_decode.run import endpoint
from experiments.E4_38_reread.run import observations, endpoint as save
from . import model as m
from .protocol import (ARMS, CELLS, DESIGN, FEATURES, LIMIT, PILOT, SEEDS, WEIGHTS,
                       WORLDS, admit, assets, configurations, stem, validate_trace)


def snapshot(kv, cells):
    """One host copy, both branches. Avoid a second full copy in device memory."""
    saved = []
    h = sha256()
    for layer in kv:
        for k in old.VISION:
            x = layer[k]
            require(x.shape == (2, 16, cells, 128) and x.dtype == DT, "KV storage")
            require(torch.isfinite(x).all().item(), "nonfinite cache")
            host = x.contiguous().cpu()
            h.update(sha256(host.view(torch.uint8).numpy()).digest())
            saved.append(host)
    return h.hexdigest(), saved


def unchanged(kv, state, saved):
    require(m.cache_state(kv) == state, "cache mutation")
    for x, host in zip((r[k] for r in kv for k in old.VISION), saved, strict=True):
        require(torch.equal(x.view(torch.int16), host.cuda().view(torch.int16)),
                "query mutated K/V")


def segment_one(net, a, cam, query, final, g, ref):
    """Engineering only. Verify first generation from original noise, no label access."""
    noise = m.sample_noise(query["noise_seed"])
    require(query["noise"] == digest(noise), "first noise")
    state = m.cache_state(a)
    x, trace = m.predict(net, a, cam, noise, 4, CELLS)
    require(trace == final["trace"] and digest(x) == final["saved"]["final"]["native"]
            and m.same(x, g) and state == m.cache_state(a) and
            old.base.signature(a) == ref["kv"], "first-segment replay")
    log(stage="first_replay", trace=trace, noise=query["noise"], endpoint=digest(x))


def isolated_control(net, g, text, camera):
    bare = m.forward(net, g, camera, text, writing=False, prefix=0,
                     offset=4, t=14., retain=True)
    return old.base.signature(bare)


def distinguish(changes):
    return (len(changes) == 54 and all(v == 0. for pair in changes[0].values() for v in pair)
            and any(v > 0. for row in changes[1:] for pair in row.values() for v in pair))


def evaluate(net, key, ref, query, final, measured, noise, engineering, prior=None, alias=None):
    s, w, side, n = key
    h, text, a = measured
    camera = m.motion(query)
    source = endpoint(Path(os.environ["E418"])/("final_"+stem(key)+".npy"), final)
    if engineering and prior is None:
        segment_one(net, a, camera, query, final, source, ref)
    g = m.visual_input(source)
    g_input, noise_id = digest(g), digest(noise)
    initial = m.cache_state(a)
    result, changes, first_layer = {}, {}, {}
    previous = None
    for arm in (ARMS if prior is None else reversed(ARMS)):
        start = old.base.clock()
        row = dict(seed=s, world=w, side=side, n=n, arm=arm, noise_seed=450000+s,
                   noise=noise_id, offset=8, measured=ref["kv"], text=ref["text"],
                   view_x=query["view_x"], code=query["code"])
        if arm == "history" and alias is not None:
            require(n == 1 and all(row[k] == alias[k] for k in row if k != "n"),
                    "nonidentical history alias")
            row.update(stage="generation", alias=0)
            log(**row)
            result[arm] = row
            continue
        check_control = engineering and arm == "separate" and prior is None
        if check_control:
            bare = isolated_control(net, g, text, camera)
        kv = m.build(net, arm, h, g, text, a, camera)
        if arm == "joint":
            changes["H"] = m.inspect_joint(a, kv)
        if arm != "history":
            offset = CELLS if arm == "joint" else 0
            for k in old.VISION:
                part = kv[0][k][:, :, offset:]
                if k in first_layer:
                    m.equal_first_layer(first_layer[k], part, k+"_"+arm)
                else:
                    first_layer[k] = part.clone()
                del part
        if arm in ("separate", "directed"):
            if check_control:
                require(old.base.signature(kv) == bare, "separate differs from no-prefix native read")
                log(stage="separate_check", layers=len(kv), signature=bare)
            if previous is None:
                previous = [{k: r[k].cpu() for k in old.VISION} for r in kv]
            else:
                changes["G"] = m.compare_new(previous, kv)
                previous = None
            kv = m.append_measured(a, kv)
        prefix = CELLS if arm == "history" else 2*CELLS
        require(old.text_hash(kv) == ref["text"] and m.cache_state(a) == initial,
                "cache or text changed")
        state = m.cache_state(kv)
        signature, stored = snapshot(kv, prefix)
        if arm == "history":
            require(signature == ref["kv"], "history identity")
        then = old.base.clock()
        x, trace = m.predict(net, kv, camera, noise, 8, prefix)
        seconds = old.base.clock()-then
        unchanged(kv, state, stored)
        del kv, stored
        require(digest(noise) == noise_id and m.cache_state(a) == initial
                and digest(h) == ref["input"] and digest(g) == g_input and
                old.text_hash(text) == ref["text"], "input changed")
        row.update(alias=None, cache=signature, prefix=prefix, trace=trace,
                   G=final["saved"]["final"]["native"] if arm != "history" else None)
        if prior is None:
            name, pin = save(key, arm, x)
            validate_trace(trace, noise_id, pin)
            row.update(file=name, saved={"final": pin}, stage="generation")
        else:
            p = prior[arm]
            require(all(p[k] == value for k, value in row.items()) and
                    p["saved"]["final"]["native"] == digest(x), "order-dependent replay")
            row.update(stage="reverse")
        row.update(seconds=old.base.clock()-start, predict_seconds=seconds)
        log(**row)
        result[arm] = row
    require(set(changes) == {"H", "G"} and previous is None and
            old.base.signature(a) == ref["kv"], "missing comparison or changed prefix")
    log(stage="drift", seed=s, world=w, side=side, n=n, reverse=prior is not None,
        H=changes["H"], G=changes["G"])
    if engineering:
        require(all(distinguish(d) for d in changes.values()), "indistinguishable writes")
    return result


@torch.no_grad()
def run(index, engineering):
    admit("write_probe" if engineering else "write")
    start = old.base.clock()
    require(not any(OUT.iterdir()) and shutil.disk_usage(OUT).free >= LIMIT and
            torch.cuda.device_count() == 1 and torch.cuda.get_device_name() ==
            "NVIDIA RTX 5880 Ada Generation" and torch.__version__ == "2.8.0+cu128" and
            torch.version.cuda == "12.8", "GPU, package or directory")
    enc, writes, queries, finals = assets()
    features = Path(os.environ["FEATURES"])
    seeds = SEEDS[:1] if engineering else SEEDS[2*index:2*index+2]
    panel = configurations(index, engineering)
    torch.manual_seed(402)
    torch.backends.cuda.matmul.allow_tf32 = False
    initialize()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    log(stage="start", shard=index, engineering=engineering, seeds=seeds, seed=402,
        design=DESIGN, features=FEATURES, weights=WEIGHTS, torch=torch.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), dtype=str(DT),
        text=old.base.PROMPT)
    prompt = staged_text(Pipe, old.base.text)
    prompt_hash = [digest(x) for x in prompt]
    gc.collect()
    torch.cuda.empty_cache()
    observations_by_seed = observations(Pipe, seeds, features, enc)
    gc.collect()
    torch.cuda.empty_cache()
    net = streamed_load(HunyuanVideo_1_5_DiffusionTransformer, "transformer/480p_i2v",
                        "ar_distilled_action_model/model.safetensors", DT, action=True)
    log(stage="rotary", tables=m.rotary(net), prompt_hash=prompt_hash)
    rows = []
    for seed in seeds:
        state = observations_by_seed[seed]
        noise = m.sample_noise(450000+seed)
        for world in WORLDS:
            group = [k for k in panel if k[:2] == (seed, world)]
            if not group:
                continue
            ref = writes[seed, world]
            obs = enc[seed, world]
            require(digest(state[0]) == obs["initial"] and digest(state[1]) == obs["vision"]
                    and obs["first"] == obs["last"] == enc[seed, "O"]["first"],
                    "world-specific observation")
            prefix = m.measured(net, prompt, state, features, seed, world, ref)
            alias = None
            for key in group:
                args = (net, key, ref, queries[key], finals[key], prefix, noise, engineering)
                completed = evaluate(*args, alias=alias)
                alias = completed["history"]
                rows.extend(completed.values())
                if key == PILOT:
                    evaluate(*args, prior=completed)
                del args
            del prefix
        log(stage="checkpoint", seed=seed, n=len(rows), seconds=old.base.clock()-start)
    require(len(rows) == len(panel)*len(ARMS) and [digest(x) for x in prompt] == prompt_hash,
            "census or prompt")
    write(OUT, "generations.jsonl", rows)
    seal = dict(generations=checksum((OUT/"generations.jsonl").read_bytes()), shard=index,
                design=DESIGN, engineering=engineering, rows=len(rows), prompt_hash=prompt_hash,
                events_before_end=checksum((OUT/"events.jsonl").read_bytes()),
                endpoints=sum(r["alias"] is None for r in rows), seconds=old.base.clock()-start,
                allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write(OUT, "seal.json", seal)
    log(stage="end", **seal)


if __name__ == "__main__":
    require(sys.argv[1:] == ["probe", "0"], "only the reviewed engineering workload is open")
    run(0, True)
