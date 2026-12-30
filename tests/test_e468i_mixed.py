import unittest
from experiments.E4_68I_convergence.mixed import queues, WORLDS


class MixedReplay(unittest.TestCase):
    def test_no_siblings_in_same_queue(self):
        entries = [dict(history=str(h), scene=w) for h in range(108) for _ in range(2)
                   for w in WORLDS]
        panels = queues(entries, 6804)
        self.assertEqual(len(panels), 9)
        for ids in panels.values():
            self.assertEqual(len(ids), 72)
            self.assertEqual(len({(entries[j]['history'], entries[j]['scene']) for j in ids}), 36)
            self.assertEqual({entries[j]['scene'] for j in ids}, set(WORLDS))
