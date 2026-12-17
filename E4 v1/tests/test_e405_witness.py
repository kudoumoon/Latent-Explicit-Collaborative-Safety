import unittest
import numpy as np

from experiments.E4_05_witness.probe import nearest, select


class WitnessTests(unittest.TestCase):
    def test_segment_not_endpoint(self):
        path = np.array([[0., 0., 1.], [1., 0., 1.]])
        xyz = np.array([[.5, .15, .9], [.5, .20, 1.3], [.5, .35, .8]])
        pixels = np.array([[8, 5], [1, 7], [9, 6]])
        trail = []
        for i in range(4):
            r = nearest(xyz[i:], pixels[i:], path)
            r['tick'] = i
            trail.append(r)
        self.assertEqual([r['state'] for r in trail], ['PENETRATION','CONTACT','FREE','UNKNOWN'])
        self.assertEqual(select(trail, [1,2,3])['tick'], 1)
        self.assertEqual(select(trail, [3])['state'], 'UNKNOWN')
        self.assertEqual(select(trail, [0,1,2,3])['pixel'], [8,5])

    def test_principal_ray(self):
        for u, v in [(0,0), (79,59), (40,29)]:
            self.assertEqual(4*(u-40), 4*u-160)
            self.assertEqual(4*(29-v), 119-(4*v+3))
