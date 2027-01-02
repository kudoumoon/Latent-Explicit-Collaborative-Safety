import socket
import unittest
from time import monotonic_ns
from experiments.E4_69_system import guard as g


class Lease(unittest.TestCase):
    def test_exact_deadline(self):
        t = g.TOKEN.pack(1,2,3,4)
        self.assertTrue(g.admit(t+b'P',t,9,10))
        for x in (t+b'P0',t+b'R',b'P',g.TOKEN.pack(1,2,4,4)+b'P'):
            self.assertFalse(g.admit(x,t,9,10))
        self.assertFalse(g.admit(t+b'P',t,10,10))

    def test_missing_and_old(self):
        with socket.socket() as s:
            with self.assertRaises(ValueError):
                g.guard(s,bytes(32),0,3*g.NS,3*g.NS,lambda:None)
        a,b = socket.socketpair(type=socket.SOCK_DGRAM)
        with a,b:
            start = monotonic_ns()+g.NS
            result = g.guard(a,bytes(32),start,start+6*g.NS,start+8*g.NS,
                             lambda:b.send(bytes(31)+b'XP'))
            self.assertEqual(result['status'],'STOP')
