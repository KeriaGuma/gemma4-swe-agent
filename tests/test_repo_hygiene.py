"""Tests for repository path and credential hygiene."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_repo_hygiene import scan_repository


class TestRepoHygiene(unittest.TestCase):
    def test_repository_contains_no_path_or_credential_leaks(self) -> None:
        violations = scan_repository(REPO_ROOT)
        self.assertEqual(violations, [], msg=f"Hygiene violations found: {violations}")


if __name__ == "__main__":
    unittest.main()
