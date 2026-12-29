"""Export the existing controlled panel without opening the scene outcome labels."""
from pathlib import Path
import sys
from experiments.E4_67C24_reader import controlled as c
from experiments.E4_67C11_value.intake import digest, dump


def export(out, outputs, bound, prior):
    data, a, count, _ = c.inputs(outputs, bound, prior)
    observation = c.d.seal(out/'data.npz', data)
    panel = c.d.seal(out/'panel.npz', dict(a, counts=count))
    pin = dump(out/'done.json', dict(script=digest(__file__), parent=c.PREV, sources=c.d.RUNS,
                                    bounds=c.old.BANK, data=observation, panel=panel))
    print('sealed', pin, flush=True)


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
