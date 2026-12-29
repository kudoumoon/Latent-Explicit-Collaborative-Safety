"""Same packed memory as D. No assumed benefit until a measured point is inserted."""
from pathlib import Path
import sys

from .score import load, predictions, memory, digest, dump


def main(out, root, cache, seg, labels, *pairs):
    models, pins = load(pairs)
    policies = {name+'_'+mode:dict(value=val) for name,v in models.items()
                if name[:-4] in ('mix','unsigned','signed','relation','clearance')
                for mode,val in predictions(v).items()}
    summary, files = memory.run(out,root,cache,seg,labels,policies)
    summary['scope'] = ('Same-tick physical measurement, V3 read-only alternatives. '
                        'Hit/credit anticipate the next extension. Peak/pq use its actual query.')
    print(dump(out/'done.json',dict(script=digest(__file__),pins=pins,files=files,
          summary=dump(out/'summary.json',summary))))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:6]), *sys.argv[6:])
