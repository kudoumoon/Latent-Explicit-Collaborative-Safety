"""Full native E4.15 prediction replay with a read-only B33/B27 archive."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.E4_01_dit.run import OUT, DT, require, digest
from experiments.E4_15_revisit import run as old
from experiments.E4_18_denoise.protocol import pin, index, SOURCE

ledger = (Path("E4 v1") / SOURCE).read_bytes()
writes, queries = index(pin(ledger))
original_forward = old.base.forward
original_layout = old.layout
original_probe = old.probe


def save(name, tensor):
    data = tensor.detach().contiguous().cpu()
    if data.dtype == DT:
        data = data.view(torch.uint16)
    a = data.numpy()
    path = OUT/(name + '.npy')
    with path.open('xb') as f:
        np.save(f, a, allow_pickle=False)
    b = np.load(path, allow_pickle=False)
    require(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name)


def layout(net, prompt, seed, state):
    first, _, videos = state
    require(first.dtype == torch.float16, "first latent dtype")
    save(f'current_{seed}', first[0, :, 0].float())
    sequence = iter(old.WORLDS)
    seen = set()

    def forward(net, x, kv, mode):
        outputs, hs, elapsed = original_forward(net, x, kv, mode)
        if mode == 'write':
            nonlocal world
            world = next(sequence)
            ref = writes[seed, world]
            require(digest(x) == ref['input'] and digest(videos[world]) == ref['z']
                    and [digest(hs[i]) for i in old.LAYERS] == ref['hidden']
                    and old.base.signature(outputs) == ref['kv']
                    and old.text_hash(outputs) == ref['text'], 'write mismatch')
            save(f'b33_{seed}_{world}', hs[33].reshape(4, 30, 52, 2048))
            save(f'vae_{seed}_{world}', videos[world][0])
        return outputs, hs, elapsed

    def probe(net, target, kv, side):
        result, seconds, pose, code = original_probe(net, target, kv, side)
        identity = digest(target)
        n, = [i for i in (0, 1) if queries[seed, world, side, i]['input'] == identity]
        ref = queries[seed, world, side, n]
        noise = target[:, :32].to(DT)
        require(digest(noise) == ref['noise'] and pose == ref['view_x'] and code == ref['code']
                and {k: digest(t) for k, t in result.items()} == ref['hashes'], 'read mismatch')
        if (world, side, n) not in seen:
            if world == 'O' and side == 'left':
                save(f'noise_{seed}_{n}', noise[0])
            save(f'b27_{seed}_{world}_{side}_{n}', result['27'].reshape(4, 30, 52, 2048))
            seen.add((world, side, n))
        return result, seconds, pose, code

    world = None
    old.base.forward, old.probe = forward, probe
    try:
        original_layout(net, prompt, seed, state)
    finally:
        old.base.forward, old.probe = original_forward, original_probe
    require(len(seen) == 16 and next(sequence, None) is None, 'incomplete layout')


@torch.no_grad()
def replay(stream=False):
    ref = [json.loads(r) for r in ledger.splitlines()]
    prior = os.environ.get('E427_PRIOR_SHA')
    if prior:
        from .resume import prepare, verify_files, publish
        stage = OUT.parent/'verified_prefix'
        stage.mkdir()
        reused, offset, prefix = prepare(Path(os.environ['W']), stage, ref, prior)

        def remaining(net, prompt, seed, state):
            if seed not in reused:
                layout(net, prompt, seed, state)
        old.layout = remaining
    else:
        old.layout = layout
    gate = 21 if stream and os.environ.get("E427_SHARED_UUID") else (27 if stream else 42)
    require(torch.cuda.device_count() == 1 and
            torch.cuda.mem_get_info()[0] >= gate*2**30, 'device gate')
    torch.manual_seed(402)
    old.initialize()
    old.predict()
    actual = [json.loads(r) for r in (OUT/'events.jsonl').read_bytes().splitlines()]
    if prior:
        # The combined sequence exists only for checking. Never synthesize
        # new raw events for a layout calculated by the earlier process.
        publish(stage, OUT)
        actual = actual[:offset] + prefix + actual[offset:]
        require(len(list(OUT.glob('*.npy'))) == 516, 'joint array count')
        verify_files(OUT, old.SEEDS, ref)
    for a, b in zip(actual, ref[:len(actual)], strict=True):
        for k in b.keys() - {'seconds', 'allocated', 'reserved'}:
            require(a[k] == b[k], k)
    require(actual[-1]['stage'] == 'end', 'incomplete')
    print('Verified 48 full writes and 192 queries plus 16 reverse checks.')


if __name__ == '__main__':
    replay()
