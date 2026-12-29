from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import e427_result as listener


class ResultTests(unittest.TestCase):
    def test_no_model_during_wait_or_failure(self):
        for end in ('invalid', 'stopped'):
            with TemporaryDirectory() as d, patch.object(listener, 'fetch', side_effect=[
                    dict(state='pending'), dict(state='disconnected'), dict(state=end)]), patch.object(
                    listener.time, 'sleep') as sleep, patch.object(listener.subprocess, 'run') as run:
                listener.listen(Path(d))
                self.assertEqual(sleep.call_count, 2)
                run.assert_not_called()

    def test_duplicate_completion_does_not_spend_twice(self):
        with TemporaryDirectory() as d, patch.object(listener, 'fetch', return_value={
                'state': 'complete'}) as fetch, patch.object(listener, 'report_input',
                return_value='unit test'), patch.object(listener.shutil, 'which', return_value='codex'), patch.object(
                listener.subprocess, 'run') as run:
            run.return_value.returncode = 0
            listener.listen(Path(d))
            listener.listen(Path(d))
            run.assert_called_once()
            fetch.assert_called_once()
            self.assertIn('read-only', run.call_args.args[0])

    def test_remote_reader_compiles(self):
        compile(listener.REMOTE, 'queue_check', 'exec')
