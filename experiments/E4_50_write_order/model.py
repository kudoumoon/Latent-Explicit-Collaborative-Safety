"""E4.50 native HY calls. All inputs are available before the second prediction."""
from pathlib import Path
import torch

from experiments.E4_01_dit.run import DT, LAYERS, digest, log, require
from experiments.E4_15_revisit import run as old
from experiments.E4_18_denoise.run import sampler
from experiments.E4_38_reread.run import buffer
from wms.dit_tap import capture
from wms.write_attention import audit_vision, same
from .protocol import CELLS

DEVICE = old.DEVICE
TEXT = ("k_txt", "v_txt")


def rotary(net):
    embeddings = [net.get_rotary_pos_embed((n, 30, 52)) for n in (4, 8, 12)]
    for small, large in zip(embeddings, embeddings[1:]):
        for x, y in zip(small, large, strict=True):
            require(same(x, y[:len(x)]), "different rotary coordinates")
    return [[digest(x) for x in pair] for pair in embeddings]


def motion(row):
    view = torch.eye(4, dtype=DT, device=DEVICE).repeat(1, 4, 1, 1)
    view[0, :, 0, 3] = torch.tensor(row["view_x"], device=DEVICE, dtype=DT)
    action = torch.tensor([row["code"]], device=DEVICE, dtype=DT)
    require(view[0, :, 0, 3].float().tolist() == row["view_x"] and
            action[0].int().tolist() == row["code"], "motion rounding")
    return view, action


def visual_input(z, first=None):
    require(tuple(z.shape) == (1, *old.SHAPE) and z.dtype == DT, "expected four BF16 states")
    pad = torch.zeros(1, 33, 4, 30, 52, device=DEVICE, dtype=torch.float32)
    if first is not None:
        require(first.dtype == torch.float16, "condition precision")
        pad[:, :32, :1] = first.cuda()
        pad[:, 32, 0] = 1
    return torch.cat((z, pad), dim=1)


def forward(net, x, camera, cache, *, writing, offset, prefix, t, retain=False):
    """No padding for omitted history. Offset and actual prefix lengths are independent."""
    from hyvideo.models.transformers import worldplay_1_5_transformer as model
    length = x.shape[2]
    require(length in (4, 8) and x.shape == (1, 65, length, 30, 52) and
            x.dtype == torch.float32 and offset in (0, 4, 8) and
            ((not writing and not retain) or float(t) == 14.), "HY contract")
    view, action = camera
    require(view.shape == (1, length, 4, 4) and action.shape == (1, length) and
            view.dtype == action.dtype == DT, "camera shape")
    ks = torch.tensor(old.K, device=DEVICE, dtype=DT).expand(1, length, 3, 3)
    clock = torch.full((length,), t, device=DEVICE, dtype=torch.float32)
    with audit_vision(model, cache, writing=writing, prefix=prefix,
                      count=length*30*52, retain=retain) as current, torch.autocast("cuda", dtype=DT):
        output = net(bi_inference=False, ar_txt_inference=False, ar_vision_inference=True,
                     hidden_states=x, timestep=clock, timestep_r=None, mask_type="i2v",
                     return_dict=False, viewmats=view, Ks=ks, action=action, kv_cache=cache,
                     cache_vision=writing, rope_temporal_size=offset+length,
                     start_rope_start_idx=offset)
    if retain:
        require(len(current) == 54 and not writing, "captured visual block")
        return current
    return output if writing else output[0]


def measured(net, prompt, state, features, seed, world, ref):
    start = old.base.clock()
    first, vision = state
    text = old.base.text_cache(net, *prompt, vision.cuda())
    z = buffer(Path(features)/f"vae_{seed}_{world}.npy", ref["z"])
    x = visual_input(z, first)
    camera = old.base.cameras("write")
    require(digest(x) == ref["input"] and old.text_hash(text) == ref["text"] and
            camera[0][0, :, 2, 3].float().tolist() == ref["view_z"] and
            camera[1][0].int().tolist() == ref["code"], "measured prefix")
    with capture(net.double_blocks, LAYERS, (1, CELLS, 2048)) as hs:
        a = forward(net, x, camera, text, writing=True, offset=0, prefix=0, t=14.)
    require(all(r[k] is None for r in text for k in old.VISION) and
            [digest(hs[i]) for i in LAYERS] == ref["hidden"] and
            all(hs[i].dtype == DT for i in LAYERS) and
            old.base.signature(a) == ref["kv"] and digest(x) == ref["input"] and
            old.text_hash(a) == old.text_hash(text) == ref["text"], "measured cache drift")
    log(**dict(ref, stage="measured", seconds=old.base.clock()-start, source_seconds=ref["seconds"]))
    return x, text, a


def sample_noise(seed):
    return torch.randn((1, *old.SHAPE), device=DEVICE, dtype=DT,
                       generator=torch.Generator(device=DEVICE).manual_seed(seed))


def predict(net, kv, camera, noise, offset, prefix):
    """Same Euler integration and BF16 storage as the E4.18 first segment."""
    x = noise.clone()
    schedule = sampler()
    trace = []
    for i, t in enumerate(schedule.timesteps):
        before = digest(x)
        model_input = visual_input(x)
        source = digest(model_input)
        require(schedule.scale_model_input(model_input, t) is model_input, "scheduler scaling")
        v = forward(net, model_input, camera, kv, writing=False, offset=offset,
                    prefix=prefix, t=t)
        require(v.dtype == DT and v.shape == x.shape, "velocity precision")
        velocity = digest(v)
        y = schedule.step(v, t, x, return_dict=False)[0]
        require(y.dtype == torch.float32 and schedule.step_index == i+1 and
                digest(model_input) == source and digest(x) == before, "Euler state changed")
        x = y.to(DT)
        trace.append(dict(i=i, t=t.item(), before=before, input=source,
                          velocity=velocity, velocity_dtype=str(v.dtype),
                          integrated=digest(y), after=digest(x)))
    return x, trace


def equal_first_layer(x, y, name):
    """Failure is logged before stopping. Compare the bits, including signed zero."""
    require(x.shape == y.shape and x.dtype == y.dtype == DT, "first-layer format")
    for branch, kind in enumerate(("rotary", "projective")):
        u, v = x[branch], y[branch]
        different = u.view(torch.int16) != v.view(torch.int16)
        if torch.any(different).item():
            log(stage="first_mismatch", name=name, branch=kind,
                unequal=int(different.sum().item()), size=u.numel(),
                maximum=float((u.float()-v.float()).abs().max().item()))
            raise ValueError("first-layer equivalence")


def drift(x, y):
    """Per branch L2 distance, computed one head group at a time on the device."""
    require(x.shape == y.shape == (2, 16, CELLS, 128) and x.dtype == y.dtype == DT,
            "two-branch layout")
    return [torch.linalg.vector_norm(a.double()-b.double()).item()
            for a, b in zip(x, y, strict=True)]


def inspect_joint(a, joint):
    result = []
    for i, (source, target) in enumerate(zip(a, joint, strict=True)):
        row = {}
        for name in old.VISION:
            x, y = source[name], target[name][:, :, :CELLS]
            if i == 0:
                equal_first_layer(x, y, name+"_H")
            row[name] = drift(x, y)
        result.append(row)
    return result


def compare_new(first, second):
    """The first of two G computations lives on the CPU to bound peak VRAM."""
    changes = []
    for i, (previous, current) in enumerate(zip(first, second, strict=True)):
        row = {}
        for name in old.VISION:
            x, y = previous[name].to(DEVICE), current[name]
            if i == 0:
                equal_first_layer(x, y, name+"_G")
            row[name] = drift(x, y)
        changes.append(row)
    return changes


def append_measured(a, new):
    """Join only after computing all layers. Consume G in place, never mutate A."""
    for previous, entry in zip(a, new, strict=True):
        require(all(entry[name] is previous[name] for name in TEXT), "text cache association")
        for name in old.VISION:
            pair = torch.cat((previous[name], entry[name]), dim=2)
            require(same(pair[:, :, :CELLS], previous[name]) and
                    same(pair[:, :, CELLS:], entry[name]), "join order")
            entry[name] = pair
    return new


def cache_state(kv):
    """Object and PyTorch mutation counters, alongside content hashes before/after prediction."""
    return tuple((id(r[k]), r[k]._version) for r in kv for k in TEXT+old.VISION)


def build(net, arm, h, g, text, a, camera):
    if arm == "history":
        return a
    if arm == "joint":
        cams = tuple(torch.cat((a0, b0), 1) for a0, b0 in
                     zip(old.base.cameras("write"), camera, strict=True))
        return forward(net, torch.cat((h, g), 2), cams, text, writing=True, prefix=0,
                       offset=0, t=14.)
    require(arm in ("separate", "directed"), "unknown treatment")
    directed = arm == "directed"
    return forward(net, g, camera, a if directed else text, writing=not directed,
                   prefix=CELLS if directed else 0, offset=4, t=14., retain=directed)
