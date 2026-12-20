from dataclasses import replace
import unittest

from experiments.E4_27_binding.capacity import GIB, State, guard, permitted


class TestAdmission(unittest.TestCase):
    def test_active_and_parked(self):
        base = State('GPU-example', 45*GIB, 0, 0, ())
        self.assertTrue(permitted(base))
        for key in ('sm', 'engine'):
            self.assertFalse(permitted(replace(base, **{key: 1})))
        for status in ('R', 'S', 'D', '?', 't'):
            self.assertFalse(permitted(replace(base, peers=((100, 101, status, GIB),))))
        peer = ((100, 101, 'T', 16*GIB),)
        shared = replace(base, peers=peer, free=30*GIB)
        self.assertTrue(permitted(shared))
        self.assertFalse(permitted(replace(shared, free=27*GIB)))
        guard(shared, replace(shared, sm=100, free=12*GIB, owned=18*GIB))
        for now in (base, replace(shared, peers=((100, 101, 'R', 16*GIB),)),
                    replace(shared, uuid='GPU-other'), replace(shared, owned=21*GIB),
                    replace(shared, free=6*GIB), replace(shared, peers=peer+peer)):
            with self.assertRaises(RuntimeError):
                guard(shared, now)

    def test_wait_resets_when_busy(self):
        from unittest.mock import Mock, patch
        import experiments.E4_27_binding.capacity as cap

        free = State('GPU-a', 45*GIB, 0, 0, ())
        gpu = Mock(uuid=free.uuid)
        gpu.sample.side_effect = [free, replace(free, sm=100), free, free, free]
        clock = iter([0, 0, 9, 9, 10, 10, 15, 15, 20, 20])
        with patch.object(cap.time, 'monotonic', side_effect=clock), patch.object(
                cap.time, 'sleep'), patch.object(cap, 'report'):
            self.assertEqual(cap.select([gpu], 50), (gpu, free))
            self.assertEqual(gpu.sample.call_count, 5)

    def test_abort_monitor(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        import experiments.E4_27_binding.capacity as cap

        s = State('GPU-a', 45*GIB, 0, 0, ())
        for failure in ('monitor', 'exit'):
            with TemporaryDirectory() as tmp, patch.object(cap, 'report'), patch.object(
                    cap.subprocess, 'Popen') as popen:
                gpu = Mock()
                gpu.sample.side_effect = [s, RuntimeError('NVML lost')]
                child = popen.return_value
                child.poll.return_value = None if failure == 'monitor' else 1
                child.wait.return_value = 1
                with self.assertRaises(RuntimeError):
                    cap.supervise(gpu, s, 'capture', 60, Path(tmp))
                self.assertEqual(child.kill.call_count, int(failure == 'monitor'))
                child.wait.assert_called_once()

    def test_capture_does_not_forward_cli(self):
        import os
        import sys
        from unittest.mock import patch
        if not os.environ.get('E427_CPU_TEST'):
            self.skipTest('requires the frozen HY import environment on the server')
        from experiments.E4_27_binding import capture
        for stream in (False, True):
            with patch.object(sys, 'argv', ['worker.py', 'capture']), patch.object(
                    capture.torch.cuda, 'device_count', return_value=1), patch.object(
                    capture.torch.cuda, 'mem_get_info', return_value=(44*GIB, 48*GIB)), patch.object(
                    capture.old, 'layout'), patch.object(capture.old, 'initialize'), patch.object(
                    capture.old, 'predict', side_effect=InterruptedError('reached prediction')):
                with self.assertRaisesRegex(InterruptedError, 'reached prediction'):
                    capture.replay(stream=stream)

    def test_official_pose_reader(self):
        import os
        if not os.environ.get('E427_CPU_TEST'):
            self.skipTest('requires frozen NoPeWorld reader')
        import json
        import numpy as np
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.E4_27_binding.official import replay_poses
        from nopeworld.training.replay import read_jsonl
        poses = np.broadcast_to(np.eye(4), (34, 5, 4, 4)).copy()
        poses[5, 2, 0, 3] = 1/3
        with TemporaryDirectory() as temp:
            f = Path(temp)/'fixture.jsonl'
            f.write_text(json.dumps(dict(candidate_poses=poses.tolist()))+'\n')
            expected = read_jsonl(f)[0]['candidate_poses']
        actual = replay_poses(poses.tolist())
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertFalse(np.array_equal(actual.astype(np.float64), poses))

    def test_lost_window_requeues_only_before_launch(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        import experiments.E4_27_binding.capacity as cap

        free = State('GPU-a', 45*GIB, 0, 0, ())
        busy = replace(free, peers=((100, 101, 'R', GIB),))
        for rc in (0, 1):
            gpu = Mock()
            gpu.sample.side_effect = [busy, replace(free, sm=100), free]
            with TemporaryDirectory() as tmp, patch.object(cap, 'report'), patch.object(
                    cap, 'select', return_value=(gpu, free)) as select, patch.object(
                    cap, 'check_assets'), patch.dict(cap.os.environ, REV='rev'), patch.object(
                    cap.subprocess, 'check_output', side_effect=[b'', b'rev']*3), patch.object(
                    cap.subprocess, 'Popen') as popen:
                popen.return_value.poll.return_value = rc
                popen.return_value.wait.return_value = rc
                args = ([gpu], float('inf'), Path(tmp), 'official', 60, Path(tmp))
                if rc:
                    with self.assertRaisesRegex(RuntimeError, 'exited 1'):
                        cap.launch_when_ready(*args)
                else:
                    cap.launch_when_ready(*args)
                self.assertEqual(select.call_count, 3)
                popen.assert_called_once()
                self.assertTrue((Path(tmp)/'start').exists())

    def test_authorized_gpu1(self):
        import os
        from unittest.mock import Mock, patch
        import experiments.E4_27_binding.capacity as cap
        s = State('GPU-a', 22*GIB, 100, 35, ((100, 111, 'R', 25*GIB),))
        sleeping = replace(s, peers=((100, 111, 'S', 25*GIB),))
        with patch.dict(os.environ, E427_SHARED_UUID=s.uuid), patch.object(cap, 'report'):
            gpu = Mock(uuid=s.uuid)
            gpu.sample.return_value = s
            self.assertEqual(cap.select([None, gpu], float('inf')), (gpu, s))
            with self.assertRaises(RuntimeError):
                cap.select([gpu], float('inf'))
            with patch.dict(os.environ, E427_SHARED_INDEX='0'):
                self.assertEqual(cap.select([gpu], float('inf')), (gpu, s))
                with self.assertRaises(RuntimeError):
                    cap.select([Mock(uuid='not-authorized'), gpu], float('inf'))
            self.assertFalse(permitted(replace(s, free=21*GIB)))
            guard(s, replace(s, peers=((100, 111, 'D', 25*GIB),)))
            guard(s, replace(sleeping, owned=15*GIB, free=7*GIB))
            for bad in (replace(s, peers=((100, 111, '?', 25*GIB),)),
                        replace(s, free=6*GIB), replace(s, owned=16*GIB),
                        replace(s, uuid='GPU-0'), replace(s, peers=s.peers*2),
                        replace(s, peers=((100, 112, 'R', 25*GIB),)),
                        replace(s, peers=((100, 111, 'R', 26*GIB),))):
                with self.assertRaises(RuntimeError):
                    guard(s, bad)

    def test_only_unused_decoder_moves_to_host(self):
        import os
        from unittest.mock import patch
        if not os.environ.get('E427_CPU_TEST'):
            self.skipTest('requires frozen HY imports')
        import torch
        from experiments.E4_01_dit import run as core
        from experiments.E4_27_binding.worker import streamed_load
        with patch.object(core, 'load') as load, patch.dict(os.environ, E427_SHARED_UUID='GPU-a'), \
                patch.object(torch.cuda, 'empty_cache'), patch.object(torch.cuda, 'memory_reserved'):
            result = streamed_load(None, 'vae', 'test', torch.float32)
            self.assertIs(result, load.return_value)
            result.decoder.cpu.assert_called_once_with()
            result.encoder.cpu.assert_not_called()
