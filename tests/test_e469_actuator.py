import socket
import unittest
from time import monotonic_ns
from experiments.E4_69_system import actuator as a


class Actuator(unittest.TestCase):
    def test_reject_renewal_after_last_step(self):
        token = a.TOKEN.pack(42,41,0,0)
        x,y = socket.socketpair(type=socket.SOCK_DGRAM)
        with x,y:
            y.send(token+b'R')
            self.assertEqual(a.lease(x,token,0,monotonic_ns()+10*a.NS)['command'],'S')

    def test_stale_then_current(self):
        token = a.TOKEN.pack(42,5,1,1)
        x,y = socket.socketpair(type=socket.SOCK_DGRAM)
        with x,y:
            y.send(a.TOKEN.pack(42,5,0,1)+b'P')
            y.send(token+b'D')
            r = a.lease(x,token,0,monotonic_ns()+100*a.NS)
            self.assertEqual((r['ignored'],r['command']),(1,'S'))
