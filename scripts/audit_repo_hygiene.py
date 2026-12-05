"""Repository security and hygiene auditor.

Scans tracked/repository text files to ensure no personal machine paths or
credentials leak into the public engineering repository.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "dist", "build"}
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".safetensors", ".bin", ".pt", ".gz", ".zip"}

# Patterns that must never appear anywhere in the public engineering repository.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal_path", re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/root/)")),
    ("credential_token", re.compile(r"(ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)")),
)

# Files allowed to mention dataset identifiers that contain substrings like "leaderboard"
# (e.g. HuggingFace dataset ID `nebius/SWE-rebench-leaderboard`) or self-referential test/audit files.
SELF_EXEMPT_RELATIVE_PATHS = {
    "scripts/audit_repo_hygiene.py",
    "tests/test_repo_hygiene.py",
}


def scan_repository(root: Path = REPO_ROOT) -> list[dict[str, object]]:
    """Return a list of hygiene violation records across all text files under `root`."""
    root = Path(root).resolve()
    violations: list[dict[str, object]] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        rel_str = rel.as_posix()
        if rel_str in SELF_EXEMPT_RELATIVE_PATHS:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in FORBIDDEN_PATTERNS:
                match = pattern.search(line)
                if match:
                    violations.append(
                        {
                            "file": rel_str,
                            "line": lineno,
                            "rule": rule_name,
                            "match": match.group(0),
                        }
                    )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    violations = scan_repository(args.root)
    payload = {"passed": not violations, "violation_count": len(violations), "violations": violations}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
