"""M17b post hoc. OUT JOIN TRACE JUDGE. No feedback into any predictor."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68I_convergence import trace as boundary
from .curve_fit import pinned
from .fixed_replay import focus, TRACE

JOIN = 'ba8eaa01b0f41d690e028d6f43293cf5f0725d2008180afbc37840a1197dec5f'


def main(out, join, trace, judge):
    meta = json.loads((join/'done.json').read_bytes())
    check(pinned(out, join) == JOIN and digest(join/'cases.npz') == meta['files']['cases.npz'],
          'frozen pair output')
    reference, col = boundary.roster(judge)
    with np.load(join/'cases.npz') as z:
        code = z['code']
        hidden = focus(trace/'audit.csv', code)
        check(np.array_equal(reference, hidden)
              and np.array_equal(col('y') > 0, code > 0)
              and np.array_equal(col('contact') > 0, z['contact']), 'same actions')
        fixed = z['stable'].mean(0) >= .5
        output = {}
        for tag in ('hy_hy', 'geometry_geometry', 'shifted_shifted'):
            alert = (z['stable_'+tag+'_risk'] & 3) != 0
            activity = (z['activity_'+tag+'_risk'] & 3) != 0
            missed = ~alert & (code == 1)
            match = missed & hidden
            rest = np.argwhere(missed & ~hidden)
            check(not (fixed & ~alert).any()
                  and missed.sum() == meta['methods']['stable'][tag]['fixed_miss'],
                  'protected fixed path')
            output[tag] = dict(
                fixed_miss=int(missed.sum()), overlap=int(match.sum()),
                components=np.unique(z['component'][np.where(match)[0]]).tolist(),
                event_dispatch=int(match.reshape(13, 3, 34).any(1).sum()),
                overlap_rows=np.argwhere(match).tolist(),
                focus_alerts=np.argwhere(hidden & alert).tolist(),
                focus_fixed=int((hidden & fixed).sum()),
                focus_activity=int((hidden & activity).sum()),
                other=[dict(h=int(i), a=int(j), **{k: float(col(k)[i, j])
                            for k in ('center', 'hit', 'kind', 'measured', 'g4')}) for i, j in rest])
    seal(out, join=JOIN, trace=TRACE, actions=boundary.ACTIONS, methods=output,
         script=digest(Path(__file__)), scope='F3 development. I1 membership is scoring only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
