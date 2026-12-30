import unittest

from experiments.E4_68M_relations.capture import ready_memory


class Preload(unittest.TestCase):
    def test_wait_for_same_requirement(self):
        values = iter(((9, 20), (6, 20), (10, 20)))
        ticks = []
        self.assertEqual(ready_memory(10, 2, [], values.__next__, ticks.append), (10, 20))
        self.assertEqual(ticks, [1, 1])

    def test_bounded_before_start(self):
        for limit in (0, 2):
            ticks = []
            with self.assertRaisesRegex(ValueError, 'admission'):
                ready_memory(10, limit, [], lambda: (9, 20), ticks.append)
            self.assertEqual(ticks, [1]*limit)
        with self.assertRaisesRegex(ValueError, 'preload'):
            ready_memory(10, 91, [], lambda: (11, 20))

    def test_telemetry_error_is_fatal(self):
        with self.assertRaisesRegex(RuntimeError, 'sensor'):
            ready_memory(10, 2, [RuntimeError('sensor')], lambda: (11, 20))
