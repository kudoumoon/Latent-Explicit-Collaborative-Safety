"""Same occupied bytes, two hypothetical extensions, physical add/delete/restore."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68B_value import memory as m
from .assess import cd, digest, dump, load


def values(row):
    h = row['pred']['neutral_source'][:,:,0]
    first = expit(np.maximum.accumulate(h, axis=1)).reshape(*cd.SHAPE,9)
    q = row['q']
    p = row['risk'][...,None]
    return {'first':first[...,1:,:], 'joint':(p*q)[...,1:,:]}


def main(out, root, cache, seg, labels, prep, *pairs):
    models, pins, _ = load(root,pairs)
    policies = {kind+'_'+name:{'value':v} for name, row in models.items()
                if name[:-4] in ('relation','unpaired','mean','blind','clearance','delta_old')
                for kind,v in values(row).items()}
    summary,files=m.run(out,root,cache,seg,labels,policies)
    summary['scope']='Fixed snapshot. First uses maximum segment logit through each extension. Joint uses p times q.'
    print(dump(out/'done.json',dict(script=digest(__file__), parent=digest(m.__file__),models=pins,
          files=files,summary=dump(out/'summary.json',summary))))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:7]),*sys.argv[7:])
