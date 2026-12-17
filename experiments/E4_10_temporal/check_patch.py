"""Check the pinned architecture against the local tensor header before loading weights."""
import json
from pathlib import Path
import sys


def validate(config, header):
    if config['patch_size'] != [1, 1, 1]:
        raise ValueError('unexpected temporal or spatial patch size')
    w = header['img_in.proj.weight']
    if w['shape'] != [2048, 65, 1, 1, 1] or w['dtype'] != 'F32':
        raise ValueError('unexpected projection tensor')


if __name__ == '__main__':
    root = Path(sys.argv[1])/'generators/hy_worldplay/weights'
    cfg = json.loads((root/'runtime/transformer/480p_i2v/config.json').read_text())
    with (root/'ar_distilled_action_model/model.safetensors').open('rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        if not 0 < n < 100_000_000:
            raise ValueError('invalid header')
        validate(cfg, json.loads(f.read(n)))
