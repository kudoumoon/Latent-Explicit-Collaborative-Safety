import unittest
from experiments.E4_69_system import joint


class Dispatch(unittest.TestCase):
    def test_gate_and_late(self):
        entries = [dict(key=[0,0,j],q=q,risk=dict(H=.5,E=.49))
                   for j,q in enumerate([.625,.75])]
        models = {k:dict(predicted=[p]) for k,p in
                  [('H',.5),('E',.6),('physical',.7),('opposite_H',.2)]}
        plans = joint.subscriptions(entries,dict(keys=[r['key'] for r in entries],
                     early=[0],results=dict(all_probe=dict(models=models))))
        self.assertEqual(plans['joint_H'][0],['recent','H'])
        self.assertEqual(plans['joint_raw_H'][0],['combo','H'])
        self.assertEqual(plans['gate_E_full'][0],['combo',None])
        self.assertTrue(all(p[1][0]!='combo' for p in plans.values()))

    def test_export_numpy_clock(self):
        import json
        import numpy as np
        t = np.float64(.5)
        record = dict(probe=None,trace=[dict(t=t,q=.625,ms=.5,count=1)],
                      paid=[dict(t=t,q=.625,cols=[3])])
        result = joint.receipts.summarize({'scene':{'arm':[record]}})
        self.assertEqual(json.loads(json.dumps(result))['scene']['arm']['all']['overdue'],0)
