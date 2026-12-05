"""Fail-closed repository- and patch-level isolation gate CLI wrapper.

Usage:
    python3 eval/assert_eval_isolation.py PATH_TO_CANDIDATE_MANIFEST [--registry eval/holdout_registry.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma4_swe_agent.evaluation.isolation import (  # noqa: E402
    DEFAULT_REGISTRY,
    assert_manifest_isolation,
    load_holdouts,
    normalized_repo,
    project_slug,
    walk_metadata,
)

__all__ = [
    "DEFAULT_REGISTRY",
    "assert_manifest_isolation",
    "load_holdouts",
    "normalized_repo",
    "project_slug",
    "walk_metadata",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Candidate training/sampling manifest (.json or .jsonl)")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="Holdout registry JSON path")
    args = parser.parse_args()
    result = assert_manifest_isolation(args.manifest, registry_path=args.registry, base_dir=REPO_ROOT)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
