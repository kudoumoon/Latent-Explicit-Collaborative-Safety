"""Keep current-tree and archived P4 checks strict and independent."""
import hashlib
import subprocess
import unittest
from unittest.mock import patch

from scripts import verify_e2_04 as audit


class SourceChecks(unittest.TestCase):
    def test_archived_bytes_require_exact_digest(self):
        sources = {'src/a.py': hashlib.sha256(b'frozen').hexdigest()}
        with patch.object(audit.subprocess, 'check_output', return_value=b'changed') as read:
            with self.assertRaisesRegex(ValueError, 'src/a.py'):
                audit.verify_sources(sources, archived=True)
            self.assertEqual(read.call_args.args[0][-1], audit.SOURCE_TREE + ':src/a.py')

    def test_missing_git_object_stops_verification(self):
        with patch.object(audit.subprocess, 'check_output',
                          side_effect=subprocess.CalledProcessError(128, 'git')):
            with self.assertRaises(subprocess.CalledProcessError):
                audit.verify_sources({'requirements.txt': 'unused'}, archived=True)

    def test_worktree_mismatch_does_not_consult_git(self):
        with patch.object(audit.subprocess, 'check_output') as read:
            with self.assertRaisesRegex(ValueError, 'requirements.txt'):
                audit.verify_sources({'requirements.txt': '0' * 64}, archived=False)
            read.assert_not_called()
