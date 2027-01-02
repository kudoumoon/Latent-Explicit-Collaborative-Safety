import unittest
import numpy as np

from wms.direct_recall import HistoryIndex, Movement, first, nominations, project, purchase


class Recall(unittest.TestCase):
    def test_missing_and_binding(self):
        path = Movement((0.,0.,0.),(1.,0.,0.),1.)
        def reader(snapshot,k):
            self.assertEqual(snapshot,'scene')
            return 1. if k in (0,1561,6239) else 0.
        memo = HistoryIndex('scene',np.eye(3),np.eye(3),reader,1)
        self.assertEqual(len(memo.bits),780)
        found,lost = memo.recall('scene',[0,0,1561,2,6239],reader,path)
        self.assertEqual([p.status for p in found],['indexed','indexed','live'])
        self.assertEqual(lost,(2,))
        self.assertEqual(project(found,np.array([1.,0.]),1,np.zeros(3),np.eye(4),
                                 np.eye(3))[0],(0,6))
        self.assertEqual(memo.recall('scene',[0,6239],None,path)[1],(0,))
        self.assertEqual(memo.recall('scene',[0],lambda *_:None,path),((),(0,)))
        with self.assertRaises(ValueError):
            memo.recall('wrong',[0],reader,path)
        with self.assertRaises(ValueError):
            memo.recall('scene',[0],lambda *_: np.nan,path)
        self.assertEqual(list(memo.hot),[6239])

    def test_nominees(self):
        x = dict(soft_sites=[1],hard_site=2,seed_sites=[None,3,2],
                 history={str(i):[dict(frame=t,cell=1) for t in (24,36,42)] for i in (1,2,3)})
        keys = nominations(x)
        self.assertEqual((len(keys),len(set(keys))),(12,6))
        del x['history']['3']
        with self.assertRaises(ValueError):
            nominations(x)

    def test_handoff(self):
        self.assertEqual(first([.01,.01]),0)
        self.assertEqual(first([.01,.02]),1)
        with self.assertRaises(ValueError):
            first([np.nan,.02])
        proposals = list(enumerate([4,4,5,6,7,8,9,10,11,12]))
        self.assertEqual(purchase([],proposals,4),list(range(4,12)))
        self.assertEqual(purchase([],proposals,None,continuous=list(range(8))),list(range(13)))
        self.assertEqual(len(set(purchase([],[],None))),8)
