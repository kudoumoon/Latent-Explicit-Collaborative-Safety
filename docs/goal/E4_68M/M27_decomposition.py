"""Read-only algebra check on published M27 scores. No training or thresholding."""
import json
from pathlib import Path

import numpy as np


def decompose(matrix):
    x,z,w,t = np.asarray(matrix, dtype=np.float64).T
    h, a, g = (x+z-w-t)/4, (x-z+w-t)/4, (x-z-w+t)/4
    delta = np.minimum(x,t)-np.maximum(z,w)
    if not np.allclose(delta,2*(g-np.maximum(abs(h),abs(a))),atol=1e-12,rtol=0.):
        raise ValueError('margin formula')
    return np.stack([h,a,g,delta],-1)


def main():
    root = Path(__file__).with_name('results')
    raw = json.loads((root/'M27_joint.json').read_text())
    ref = json.loads((root/'m68actorder1.json').read_text())
    result = {}
    for k,v in raw['summary'].items():
        coeff = decompose(v['risk'])
        h,a,g,delta = coeff.T
        if np.flatnonzero(delta>0).tolist()!=v['accepted']:
            raise ValueError('joint order mismatch')
        counts = ref['panels']['all']['rows'][k]['joint']
        if (int((g>abs(h)).sum()),int((g>abs(a)).sum()),int((g>0).sum())) != (
                counts['both'],counts['both_actions'],counts['interaction']):
            raise ValueError('strict margin or comparison mismatch')
        positive = g>0
        h_ok, a_ok = g>abs(h), g>abs(a)
        result[k] = dict(nonpositive=int((~positive).sum()),
                         history_offset_only=int((positive & ~h_ok & a_ok).sum()),
                         movement_offset_only=int((positive & h_ok & ~a_ok).sum()),
                         both_offsets=int((positive & ~h_ok & ~a_ok).sum()),
                         passed=int((delta>0).sum()), values=coeff.tolist())
    return dict(columns=['history_offset','movement_offset','interaction','strict_margin'],
                rows=raw['rows'],summary=result)


if __name__ == '__main__':
    print(json.dumps(main(),sort_keys=True,indent=2,allow_nan=False))
