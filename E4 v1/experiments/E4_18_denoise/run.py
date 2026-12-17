"""Four native HY Euler steps plus a crossed final update with frozen incoming state."""
import gc
import json

import torch

from experiments.E4_01_dit.run import DT, LAYERS, OUT, digest, initialize, load, log, require
from experiments.E4_02_history import run as base
from experiments.E4_15_revisit import run as old
from .protocol import ARMS, SEEDS, SIDES, STEPS, WORLDS, index, order


DEVICE = base.DEVICE


def sampler():
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.commons import PIPELINE_CONFIGS
    shift = PIPELINE_CONFIGS['480p_i2v']['flow_shift']
    require(shift == 5., '480p shift')
    schedule = Pipe._create_scheduler(shift)
    schedule.set_timesteps(4, device=DEVICE)
    require(schedule.timesteps.dtype == torch.float32 and len(schedule.timesteps) == 4 and
            all(abs(t-e) < .0001 for t, e in zip(schedule.timesteps.tolist(), STEPS, strict=True))
            and schedule.sigmas.tolist()[-1] == 0., 'unexpected schedule')
    return schedule


def step(net, kv, side, x, schedule, i, pin):
    t = schedule.timesteps[i]
    require(x.dtype == DT and tuple(x.shape) == (1, *old.SHAPE), 'state precision')
    condition = torch.zeros(1, 33, 4, 30, 52, dtype=torch.float32, device=DEVICE)
    model_input = torch.cat([x, condition], 1)
    identity = digest(model_input)
    require(schedule.scale_model_input(model_input, t) is model_input, 'scaling')
    seen = []

    def change_clock(module, args, kwargs):
        # Check the camera replay against the first-step ledger.
        require(not seen and kwargs['timestep'].dtype == torch.float32 and
                kwargs['viewmats'][0, :, 0, 3].float().tolist() == pin['view_x'] and
                kwargs['action'][0].int().tolist() == pin['code'], 'camera substitution')
        seen.append(True)
        return args, dict(kwargs, timestep=torch.full((4,), t, device=DEVICE, dtype=torch.float32))

    # old.probe installs its own hook internally. Use it unchanged for the verified
    # first step. Later steps apply the saved, bit-identical camera and time here.
    if i == 0:
        result, _, poses, codes = old.probe(net, model_input, kv, side)
        require(poses == pin['view_x'] and codes == pin['code'] and identity == pin['input']
                and {k: digest(v) for k, v in result.items()} == pin['hashes'], 'first step drift')
    else:
        def replay(module, args, kwargs):
            old.check_camera(kwargs, False)
            view = torch.eye(4, dtype=DT, device=DEVICE).repeat(1, 4, 1, 1)
            view[0, :, 0, 3] = torch.tensor(pin['view_x'], device=DEVICE, dtype=DT)
            action = torch.tensor([pin['code']], device=DEVICE, dtype=DT)
            return change_clock(module, args, dict(kwargs, viewmats=view, action=action))

        with net.register_forward_pre_hook(replay, with_kwargs=True):
            result, _ = base.query(net, model_input, kv, side)
        require(seen == [True], 'replayed camera')
    v = result['output']
    before = digest(x)
    y = schedule.step(v, t, x, return_dict=False)[0]
    require(y.dtype == torch.float32 and schedule.step_index == i+1 and digest(x) == before
            and digest(model_input) == identity, 'input or schedule mutation')
    # Assignment to the BF16 latent buffer in the installed AR pipeline.
    out = y.to(DT)
    return out, v, dict(i=i, t=t.item(), input=identity, before=before, velocity=digest(v),
                     velocity_dtype=str(v.dtype), integrated=digest(y), after=digest(out))


def layout(net, prompt, seed, state, writes, queries):
    first, vision, videos = state
    cond = torch.zeros(1, 33, 4, 30, 52, device=DEVICE)
    cond[:, :32, :1] = first.cuda()
    cond[:, 32, 0] = 1
    cache = base.text_cache(net, *prompt, vision.cuda())
    text = old.text_hash(cache)
    anchors = {}
    for world in WORLDS:
        start = base.clock()
        original = writes[seed, world]
        z = videos[world].cuda()
        x = torch.cat([z, cond], 1)
        require(text == original['text'] and digest(z) == original['z']
                and digest(x) == original['input'], 'history input')
        kv, hs, _ = base.forward(net, x, cache, 'write')
        require(digest(x) == original['input'] and base.signature(kv) == original['kv']
                and [digest(hs[i]) for i in LAYERS] == original['hidden']
                and old.text_hash(kv) == old.text_hash(cache) == text
                and all(row[k] is None for row in cache for k in old.VISION), 'history drift')
        snapshot = [v.clone() for v in old.visual(kv)]
        log(stage='write', **original, seconds=base.clock()-start)
        recorded = {}
        for repeat in range(2 if seed == SEEDS[0] else 1):
            # Reverse all queries, including intervention arms. O anchors are immutable.
            for arm in (ARMS[::-1] if repeat else ARMS):
                for side, n in order(seed, repeat):
                    start = base.clock()
                    pin = queries[seed, world, side, n]
                    require(pin['kv'] == original['kv'] and pin['text'] == text and
                            pin['noise_seed'] == seed+100000*n, 'query key')
                    schedule = sampler()
                    if arm == 'final':
                        x = torch.randn((1, *old.SHAPE), device=DEVICE, dtype=DT,
                                        generator=torch.Generator(device=DEVICE).manual_seed(pin['noise_seed']))
                        require(digest(x) == pin['noise'], 'noise')
                    else:
                        x = anchors[arm, n].clone()
                    trace = []
                    tensors = {}
                    for i in (range(4) if arm == 'final' else (3,)):
                        if world == 'O' and arm == 'final' and i == 3 and not repeat:
                            anchors[side, n] = x.clone()
                            tensors['anchor'] = x
                        x, velocity, info = step(net, kv, side, x, schedule, i, pin)
                        trace.append(info)
                        if arm != 'final':
                            tensors[arm+'_velocity'] = velocity
                        if i == 0:
                            tensors['first'] = x
                    tensors[arm] = x
                    require(old.text_hash(kv) == text and all(torch.equal(a, b)
                            for a, b in zip(snapshot, old.visual(kv), strict=True)), 'modified cache')
                    key = arm, side, n
                    if world == 'O' and arm == side:
                        natural = recorded['final', side, n][0][-1]
                        require(trace[-1] == natural, 'natural anchor mismatch')
                    if arm != 'final':
                        require(trace[0]['before'] == digest(anchors[arm, n]), 'anchor drift')
                    if repeat:
                        prior, saved = recorded[key]
                        require(trace == prior and all(digest(t) == saved[name]['native']
                                for name, t in tensors.items()), 'order mismatch')
                    else:
                        saved = {name: old.save(OUT/f'{name}_{seed}_{world}_{side}_{n}.npy', t[0])
                                 for name, t in tensors.items()}
                        recorded[key] = trace, saved
                    log(stage='reverse' if repeat else 'query', seed=seed, world=world, arm=arm,
                        side=side, n=n, trace=trace, saved=saved, seconds=base.clock()-start)
        del kv, snapshot, hs


@torch.no_grad()
def predict():
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 42*2**30, 'device gate')
    torch.manual_seed(402)
    initialize()
    writes, queries = index(json.loads((OUT/'pins.json').read_text()))
    schedule = sampler()
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline as Pipe
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer
    require(not (OUT/'events.jsonl').exists() and not list(OUT.glob('pred_*.npy')), 'old predictions')
    start = base.clock()
    log(stage='start', seeds=SEEDS, worlds=WORLDS, sides=SIDES, layers=LAYERS, prompt=base.PROMPT,
        times=schedule.timesteps.tolist(), sigmas=schedule.sigmas.tolist(),
        K_nominal=old.K, K_bf16=torch.tensor(old.K, device=DEVICE, dtype=DT).float().tolist(),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), write_t=14, query_t=1000)
    prompt = base.text(Pipe)
    prompt_hash = [digest(x) for x in prompt]
    gc.collect()
    torch.cuda.empty_cache()
    states = old.histories(Pipe)
    gc.collect()
    torch.cuda.empty_cache()
    net = load(HunyuanVideo_1_5_DiffusionTransformer, 'transformer/480p_i2v',
               'ar_distilled_action_model/model.safetensors', DT, action=True)
    require(len(net.double_blocks) == 54 and not net.training, 'backbone')
    for seed in SEEDS:
        layout(net, prompt, seed, states.pop(seed), writes, queries)
    require([digest(x) for x in prompt] == prompt_hash, 'text input changed')
    log(stage='end', allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
        seconds=base.clock()-start, prompt_hash=prompt_hash)


if __name__ == '__main__':
    predict()
