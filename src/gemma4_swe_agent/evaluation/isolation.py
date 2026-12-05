"""Fail-closed repository-, task-, slug-, and patch-SHA isolation gate for SWE evaluations."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = REPO_ROOT / "eval" / "holdout_registry.json"


def resolve_default_registry(cwd: Path | None = None) -> Path:
    """Resolve `eval/holdout_registry.json` across editable checkouts and installed wheels."""
    if DEFAULT_REGISTRY.is_file():
        return DEFAULT_REGISTRY
    search_root = Path.cwd() if cwd is None else Path(cwd)
    for base in (search_root, *search_root.parents):
        candidate = base / "eval" / "holdout_registry.json"
        if candidate.is_file():
            return candidate
    return DEFAULT_REGISTRY


def normalized_repo(value: str) -> str:
    return value.strip().casefold().removesuffix(".git")


def project_slug(value: str) -> str:
    return re.sub(r"[-_.]+", "-", normalized_repo(value).rsplit("/", 1)[-1])


def walk_metadata(node: Any, ids: set[str], repos: set[str], patches: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"repo", "repository", "canonical_repo", "repo_family"} and isinstance(value, str) and "/" in value:
                repos.add(normalized_repo(value))
            if key in {"instance_id", "task_id"} and isinstance(value, str):
                ids.add(value.casefold())
            if (
                key in {"source_patch_SHA", "patch_SHA", "patch_sha256", "normalized_patch_fingerprint"}
                and isinstance(value, str)
            ):
                patches.add(value)
            if key == "patch" and isinstance(value, str):
                patches.add(hashlib.sha256(value.encode("utf-8")).hexdigest())
            if isinstance(value, (dict, list)):
                walk_metadata(value, ids, repos, patches)
    elif isinstance(node, list):
        for item in node:
            walk_metadata(item, ids, repos, patches)


def load_holdouts(
    registry_path: Path,
    *,
    base_dir: Path | None = None,
) -> tuple[set[str], set[str], set[str], set[str], int]:
    """Load SHA-256-pinned holdout cohorts and return held IDs, repos, project slugs, and patch hashes."""
    registry_path = Path(registry_path).resolve()
    root = Path(base_dir).resolve() if base_dir is not None else registry_path.parents[1]
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    held_ids: set[str] = set()
    held_repos: set[str] = set()
    held_slugs: set[str] = set()
    held_patches: set[str] = set()

    for cohort in registry["cohorts"]:
        cohort_path = root / cohort["path"]
        actual_sha = hashlib.sha256(cohort_path.read_bytes()).hexdigest()
        if actual_sha != cohort["sha256"]:
            raise AssertionError(
                f"Holdout manifest SHA mismatch for {cohort_path}: {actual_sha} != {cohort['sha256']}"
            )
        payload = json.loads(cohort_path.read_text(encoding="utf-8"))
        for task in payload["tasks"]:
            held_ids.add(task["instance_id"].casefold())
            if cohort.get("exclude_repository", False):
                for key in ("repo", "canonical_repo", "repo_family"):
                    if task.get(key):
                        held_repos.add(normalized_repo(task[key]))
                        held_slugs.add(project_slug(task[key]))
            for key in ("patch_SHA", "normalized_patch_SHA"):
                if task.get(key):
                    held_patches.add(task[key])

    return held_ids, held_repos, held_slugs, held_patches, len(registry["cohorts"])


def assert_manifest_isolation(
    manifest_path: Path,
    *,
    registry_path: Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify a candidate training/sampling JSON or JSONL manifest has zero overlap with held-out cohorts."""
    manifest_path = Path(manifest_path)
    resolved_registry = resolve_default_registry() if registry_path is None else Path(registry_path)
    held_ids, held_repos, held_slugs, held_patches, cohort_count = load_holdouts(
        resolved_registry, base_dir=base_dir
    )

    ids: set[str] = set()
    repos: set[str] = set()
    patches: set[str] = set()

    raw_text = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix == ".jsonl":
        for line in raw_text.splitlines():
            if line.strip():
                walk_metadata(json.loads(line), ids, repos, patches)
    else:
        walk_metadata(json.loads(raw_text), ids, repos, patches)

    if not (ids or repos):
        raise AssertionError(
            "No task or repository metadata found; supply a source manifest, not token-only files."
        )

    for instance_id in list(ids):
        match = re.fullmatch(r"([\w.-]+)__([\w.-]+)-\d+", instance_id)
        if match:
            repos.add(f"{match.group(1)}/{match.group(2)}")

    overlaps = {
        "tasks": sorted(ids & held_ids),
        "repositories": sorted(repos & held_repos),
        "conservative_same_project_names": sorted({r for r in repos if project_slug(r) in held_slugs}),
        "patches": sorted(patches & held_patches),
    }
    if any(overlaps.values()):
        raise AssertionError("EVALUATION_DATA_OVERLAP: " + json.dumps(overlaps, ensure_ascii=False))

    return {
        "passed": True,
        "manifest": str(manifest_path),
        "task_metadata_count": len(ids),
        "repo_metadata_count": len(repos),
        "holdout_cohorts": cohort_count,
    }
