import unittest

from experiments.E4_66_admission.summary import contrast, duplicates, shortcut


class Contrasts(unittest.TestCase):
    def setUp(self):
        self.a = dict(arm='0', unit='u', id='p', family='F1', task='native', split='train',
                      send_bank='0', command=[0,0,1], protocol='', K='k', motion='m', query='a',
                      uv='', mask='m', truth='BLOCK', shape=[45], rgb='a', rgb1='b', rgb13='c',
                      depth='d', depth1='e', depth13='f')
        self.b = dict(self.a, arm='1', truth='CONTACT', rgb='different')

    def test_history(self):
        c = contrast(self.a, self.b)
        self.assertTrue(c['rgb_strict_before_13'])
        self.assertTrue(c['rgbd_needs_before_1'])
        self.assertFalse(contrast(self.a, dict(self.b, motion='other'))['rgb_eligible'])
        self.assertFalse(contrast(self.a, dict(self.b, command=[1,0,0]))['fixed'])
        self.assertTrue(contrast(self.a, dict(self.b, rgb='a'))['rgb_unresolved'])
        self.assertFalse(contrast(self.a, dict(self.b, query='other'))['rgb_strict_before_1'])

    def test_crossover(self):
        rows = [self.a, dict(self.b, split='dev', shape=[13])]
        self.assertEqual(duplicates(rows)['rgb1']['dev_shared'], 1)
        self.assertEqual(duplicates(rows)['rgb']['shared'], 0)
        metrics = shortcut(rows)['frames']['total']
        self.assertEqual(metrics['error_CONTACT'], 1)
        self.assertEqual(metrics['unseen'], 1)
