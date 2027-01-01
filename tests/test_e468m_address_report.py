import unittest
import numpy as np

from experiments.E4_68M_relations import witness_distribution as m


class DistributionTest(unittest.TestCase):
    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)

    def test_exact_replacement(self):
        x = np.log(np.array([[[1.,3.,2.,5.]], [[5.,4.,2.,3.]]]))
        z = {'joint_addr':x, 'joint_base':np.array([[1.],[-1.]]),
             'joint_u':np.zeros(2), 'joint':np.zeros((2,1))}
        mask = np.array([[[True,False,False,False],[False,True,True,True]]])
        h = a = np.array([0])
        k = np.array([1])
        swap = m.contrast(z, 'joint', h, a, k, mask)
        np.testing.assert_allclose(swap[0], [[1+np.log(16),-1+np.log(11)],
                                            [1+np.log(11),-1+np.log(16)]])
        other = {name.replace('joint','shifted'):v for name,v in z.items()}
        out = m.contrast(other, 'shifted', h, a, k, mask)
        np.testing.assert_allclose(out[0,0], [1+np.log(12),-1+np.log(15)])

    def test_synthetic_report(self):
        rng = np.random.default_rng(75)
        n, a, b = 39, 34, 7
        h = np.arange(90) % 12*3
        t = np.arange(90)//12
        swaps = np.stack([h,t,h+1,t], 1)
        alt = np.full(len(h), 22)
        truth = np.full((n,a,b), 3, int)
        truth[h,t,0] = 0
        truth[h[:84],t[:84],1] = 1
        good = np.arange(58)
        mask = np.zeros((58,2,b), bool)
        mask[:,0,0], mask[:55,1,1] = True, True
        y = (truth == 0).any(-1)
        y[0,10:16] = True
        no = np.zeros_like(y)
        addr = rng.normal(size=truth.shape)
        u = np.zeros(n)
        z = dict(active_block=y, fixed_block=no, contact=no, family=np.arange(n)//3,
                 baseline=no, reference=no, swaps=swaps, alt=alt,
                 joint_addr=addr, joint_base=np.zeros_like(y,float), joint_u=u,
                 joint=m.mass(addr,u[:,None]))
        r = m.problem(z, truth, 'joint', good, mask)
        self.assertEqual(r['located'][0], 90)
        self.assertEqual(r['absent'][0], 6)
        self.assertEqual(len(r['within']), 84)
        self.assertTrue(r['joint_loss'] > r['nll'])
    def test_bound_is_for_odds(self):
        x = np.log(np.array([[[2.,6.,1.]], [[1.,1.,4.]]]))
        u = np.zeros(2)
        norm = m.mass(x, u[:,None])
        y = np.array([[.4],[-.3]])
        z = dict(joint=y, joint_addr=x, joint_base=y-norm,
                 joint_u=u, swaps=np.array([[0,0,1,0]]))
        truth = np.array([[[0,1,1]], [[1,1,1]]])
        out = m.support_audit(z, truth, 'joint', np.exp(x-norm[...,None]))
        self.assertEqual(out['possible'], 0)
        np.testing.assert_allclose(out['fractions'], [[.2,.7]])
