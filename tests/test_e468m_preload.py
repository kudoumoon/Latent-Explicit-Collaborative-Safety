import unittest

from experiments.E4_68M_relations.capture import phase_memory, ready_memory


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


class Transition(unittest.TestCase):
    def test_dit_can_wait_without_retrying_vision(self):
        sizes, steps = iter([(7, 20), (9, 20), (10, 20)]), []
        self.assertEqual(phase_memory(10, [], sizes.__next__, steps.append), 10)
        self.assertEqual(steps, [1, 1])

    def test_monitor_failure_during_wait(self):
        fail = []
        with self.assertRaisesRegex(RuntimeError, 'sensor'):
            phase_memory(10, fail, lambda: (8, 20),
                         lambda t: fail.append(RuntimeError('sensor')))
        with self.assertRaisesRegex(ValueError, 'invalid phase'):
            phase_memory(21, [], lambda: (8, 20))
