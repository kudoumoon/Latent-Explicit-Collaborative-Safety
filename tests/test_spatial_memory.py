import io
import json
import unittest
import numpy as np
from scripts.memory_replay import packets
from wms.shadow import replay
from wms.spatial import Body, Config, SpatialMemory, distances, observe


def step(m,packet):
    return m.update(observe(packet['frame'],**packet['sensor']),packet['candidates'])


class SpatialTests(unittest.TestCase):
    def test_sweep(self):
        p=np.array([[.3,0.,1.6],[.5,.5,1.],[0.,.3,1.]])
        path=np.array([[0.,0.,1.],[.5,0.,1.],[.5,.8,1.]])
        np.testing.assert_allclose(distances(p,path,.3),[.3,0.,.3],atol=1e-9)

    def test_no_imputation(self):
        for field in ['depth','K','camera_to_world']:
            a=next(packets())
            del a['frame'][field]
            m=SpatialMemory()
            step(m,a)
            self.assertEqual(m.snapshot().query('x',[])['decision'],'UNKNOWN')
        for k,v in [('meters_per_unit',None),('error_m',.2),('pose_ok',False)]:
            a=next(packets())
            a['sensor'][k]=v
            m=SpatialMemory()
            step(m,a)
            self.assertTrue(m.snapshot().reason)

    def test_drift(self):
        a,b=packets()
        m=SpatialMemory()
        step(m,a)
        m.commit(**a['actual'])
        b['frame']['camera_to_world'][0,3]=.10
        self.assertEqual(step(m,b)['invalid'],'pose_discontinuity')
        self.assertEqual(len(m.snapshot().surface),0)

    def test_transaction(self):
        a,b=packets()
        m=SpatialMemory()
        step(m,a)
        first=m.snapshot()
        before=first.digest()
        with self.assertRaises(ValueError):
            first.surface.flags.writeable=True
        with self.assertRaises(ValueError):
            step(m,b)
        m.commit(**a['actual'])
        with self.assertRaises(ValueError):
            m.commit(**a['actual'])
        step(m,b)
        self.assertEqual(first.digest(),before)
        s=m.snapshot()
        with self.assertRaises(ValueError):
            s.query('vertical',[[0,0,1],[1,1,2]])
        self.assertEqual(s.query('long',b['candidates']['long'])['decision'],'REJECT')
        self.assertLessEqual(s.payload,m.cfg.limit)

    def test_offer_order_and_future(self):
        for arm in ['movement','forward','ball']:
            hashes=[]
            for reverse in [False,True]:
                a,b=packets()
                if reverse:
                    a['candidates']=dict(reversed(list(a['candidates'].items())))
                    b['frame']['depth'][:]=2.
                m=SpatialMemory(Config(rank='movement',write=arm,slots=32))
                step(m,a)
                hashes.append(m.snapshot().digest())
                m.commit(**a['actual'])
                step(m,b)
            self.assertEqual(*hashes)

    def test_replay(self):
        log=io.StringIO()
        state=replay(packets(),log)
        records=list(map(json.loads,log.getvalue().splitlines()))
        self.assertEqual(records[-1]['snapshot'],state.digest())
        self.assertIsNone(records[-1]['actual'])
        self.assertEqual(records[-1]['answers'][1]['source']['tick'],1)

    def test_replay_boundary(self):
        a,b=packets()
        b['episode']='other'
        with self.assertRaisesRegex(ValueError,'episode'):
            replay([a,b],io.StringIO())
        for k in ('meters_per_unit','error_m'):
            a=next(packets())
            a['sensor'][k]=np.nan
            log=io.StringIO()
            replay([a],log)
            packet=json.loads(log.getvalue())
            self.assertIsNone(packet['sensor'][k])
            self.assertEqual(packet['answers'][0]['decision'],'UNKNOWN')
            self.assertEqual(packet['answers'][0]['reason'],'scale_or_error')

    def test_prune_and_reserved(self):
        a,b=packets()
        for method in ['oldest','spread']:
            m=SpatialMemory(Config(slots=64,reserve=16,points=method))
            step(m,a)
            m.commit(**a['actual'])
            e=step(m,b)
            self.assertLessEqual(e['surface'],64)
            self.assertLessEqual(e['secondary'],16)
            s=m.snapshot()
            for p in b['candidates'].values():
                self.assertEqual(s.query('p',p),s.query('p',p,prune=True))
