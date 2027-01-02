import json
from pathlib import Path
import unittest

import numpy as np

from wms.review_scope import Scope
from wms.scoped_coordination import issue, settle
from wms.static_prefix import StaticPrefix
from wms.v4 import Proof

DATA = Path(__file__).resolve().parents[1]/'docs/goal/E4_69/results'


class Contract(unittest.TestCase):
    def test_replay_nominated_blocks(self):
        prior = json.loads((DATA/'c60/reuse.json').read_bytes())
        audit = json.loads((DATA/'c61/c5.json').read_bytes())['rows']
        billed = upgrades = 0
        for request, raw in zip(prior, audit, strict=True):
            key = request['key']
            scope = Scope(key, tuple(request['tiles']), tuple(request['tied']), tuple(request['passed']))
            before = tuple(Proof(f'{key}/{j}',state,'original') for j,state in enumerate(raw['base']))
            index = request['picks']['geo_H']
            # Adapter test uses the sealed nomination, not fresh feature inference.
            order = issue(scope,before,alerts=np.asarray(request['alert']),
                          conflicts=np.asarray(request['conflict']),affinity=np.eye(9)[index])
            obs = None
            if order.tile is not None:
                self.assertEqual(order.tile,raw['tiles'][index])
                billed += 1
                r = raw['scans'][index]
                obs = StaticPrefix(order.receipt_key,
                                   np.inf if r['start'] is None else r['start'],r['pixel'])
            results = settle(order,obs,timely=True,applicable=np.ones(3,bool))
            for j,decision in enumerate(results):
                if decision.state != before[j].state:
                    self.assertEqual((before[j].state,decision.state,raw['truth'][j]),
                                     ('PASS','REJECT','PENETRATION'))
                    upgrades += 1
        self.assertEqual((billed,upgrades),(72,28))

    def test_invalid_review(self):
        scope = Scope("s", tuple(range(9)), (4,), (True, False, False))
        before = tuple(Proof(f's/{j}',s,'original') for j,s in enumerate(('PASS','UNKNOWN','REJECT')))
        flags = np.ones(3,bool)
        order = issue(scope,before,alerts=flags,conflicts=~flags,affinity=np.ones(9))
        with self.assertRaises(ValueError):
            settle(order,StaticPrefix('other', .1, 0),timely=True,applicable=flags)
        for timely, app in ((False,flags),(True,~flags)):
            out = settle(order,StaticPrefix('s/4', .1, 0),timely=timely,applicable=app)
            self.assertEqual(out[0].state,'UNKNOWN')
            self.assertEqual(out[1].state,'UNKNOWN')
        out = settle(order,None,timely=True,applicable=flags)
        self.assertEqual([d.state for d in out],['UNKNOWN','UNKNOWN','REJECT'])


    def test_malformed_witness(self):
        for start, pixel in ((np.nan, 0), (np.nan, None), (np.inf, 0), (-np.inf, None),
                             (0.3, None), (0.3, -1), (0.3, True), (True, 1)):
            with self.subTest(start=start, pixel=pixel), self.assertRaises(ValueError):
                StaticPrefix('s/4', start, pixel)
