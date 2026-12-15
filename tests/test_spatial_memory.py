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

    def test_no_surface_no_pass(self):
        from dataclasses import replace
        from wms.spatial import FREE, _target_cells
        a=next(packets())
        m=SpatialMemory()
        step(m,a)
        state=m.snapshot()
        path=np.array(a['candidates']['short'])
        cells=_target_cells(path,Body(),state.config.step)
        f=np.zeros(len(cells),FREE)
        f['cell']=cells
        empty=replace(state,surface=state.surface[:0],free=f)
        result=empty.query('q',path)
        self.assertEqual((result['missing'],result['physical'],result['gap'],result['decision']),
                         (0,None,None,'UNKNOWN'))

    def test_archive_is_only_a_cue(self):
        from dataclasses import replace
        from wms.spatial import FREE, INDEX, _target_cells
        a=next(packets())
        m=SpatialMemory(Config(archive=80,free_slots=1536))
        step(m,a)
        s=m.snapshot()
        path=np.array(a['candidates']['short'])
        cells=_target_cells(path,Body(),s.config.step)
        f=np.zeros(len(cells),FREE)
        f['cell']=cells
        clear=replace(s,free=f)
        record=np.zeros(1,INDEX)
        record['cell']=np.rint(path[1]/.25)
        cue=replace(clear,index=record)
        self.assertEqual(clear.query('q',path)['decision'],'PASS')
        self.assertEqual(cue.query('q',path)['decision'],'UNKNOWN')
        self.assertEqual(clear.query('q',path)['gap'],cue.query('q',path)['gap'])
        self.assertEqual(clear.config.limit,Config().limit)

    def test_bounded_cycles(self):
        m=SpatialMemory(Config(archive=8,radius=1.5,slots=32,free_slots=120))
        a=next(packets())
        eye=a['frame']['camera_to_world'][:3,3]
        written=False
        for t in range(512):
            eye[0]=0. if t%2==0 else -1.
            a['frame']['depth'][:]=.9-eye[0]
            a['sensor'].update(tick=t,seconds=t/5.)
            event=m.update(observe(a['frame'],**a['sensor']))
            written |= event['index']>0
            self.assertLessEqual(event['payload'],m.cfg.limit)
            self.assertLessEqual(event['index'],8)
            m.commit('observed',[eye,[-1.-eye[0],0.,1.]])
        self.assertTrue(written)

    def test_sparse_history_does_not_exceed_reserve(self):
        from wms.spatial import SURF, _compress
        s=np.zeros(200,SURF)
        s['p'][:,0]=np.tile(np.arange(100)*.05,2)
        s['t'][:100]=1
        s['p'][100:,1]=.01
        for policy in ('oldest','spread'):
            for reserve,expected in [(64,64),(0,100)]:
                result,n,loss=_compress(s,np.zeros(3),[],Config(points=policy,reserve=reserve))
                self.assertEqual((len(result),n,loss),(100+expected,expected,0))
