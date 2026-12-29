import unittest
from types import SimpleNamespace

from wms.dit_tap import capture


class Block:
    hook = None
    shape = (1, 2, 3)

    def register_forward_hook(self, callback):
        self.hook = callback
        return SimpleNamespace(remove=lambda: setattr(self, 'hook', None))

    def detach(self):
        return self

    def clone(self):
        return object()

    def fire(self):
        return self.hook(self, (), (self, {}))


class CaptureTests(unittest.TestCase):
    def test_read_only(self):
        b = Block()
        with capture([b], [0], b.shape) as taps:
            self.assertIsNone(b.fire())
        self.assertIsNot(taps[0], b)
        self.assertIsNone(b.hook)

    def test_wrong_calls_release(self):
        for count in (0, 2):
            b = Block()
            with self.assertRaises(ValueError), capture([b], [0], b.shape):
                for _ in range(count):
                    b.fire()
            self.assertIsNone(b.hook)

    def test_order_and_shape(self):
        a, b = Block(), Block()
        with self.assertRaises(ValueError), capture([a, b], [0, 1], a.shape):
            b.fire()
            a.fire()
        with self.assertRaises(ValueError), capture([a], [0], (1, 3, 2)):
            a.fire()
        self.assertIsNone(a.hook)
        self.assertIsNone(b.hook)
