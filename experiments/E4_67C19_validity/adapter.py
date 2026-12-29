"""C19-D1a. Project sensor metadata into the frozen C4 input contract."""
import json
from pathlib import Path
import sys

from wms.safemove import require
from experiments.E4_66C_hy.capture import read
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked

INPUT = 'cf82c6df87925a71b74b3adfe84ca39f292ad807ab6d652cabbf1ef97f401850'
INDEX = '5ead92547e52dc791143a20c52128ba4a9b0d5ecfdef1b8d8eea0828eb13e1f2'


def adapt(item):
    require(item['shape'] == [13, 480, 832, 3], 'source shape')
    return dict(item, shape=item['shape'][:3])


def main(out, source):
    require(check(source, INPUT)['index'] == INDEX, 'source index')
    items = json.loads(_checked(source/'index.json', INDEX))
    require(len(items) == 108, 'population')
    (out/'numeric').mkdir()
    adapted = []
    for i, item in enumerate(items):
        name = f'numeric/{i:03d}.npz'
        with (out/name).open('xb') as f:
            f.write(_checked(source/name, item['file']))
        entry = adapt(item)
        rgb, path, _ = read(out, i, entry)
        require(list(rgb.shape) == item['shape'] and path.shape == (4, 4, 4), 'original read')
        adapted.append(entry)
    dump(out/'done.json', dict(source=INPUT, index=dump(out/'index.json', adapted),
                               summary=dump(out/'summary.json', dict(original=INDEX,
                                                                     checked=len(adapted)))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
