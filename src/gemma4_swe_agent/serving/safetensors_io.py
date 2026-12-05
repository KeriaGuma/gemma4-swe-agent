"""Zero-dependency binary safetensors reader/writer for deterministic adapter transformations.

This avoids requiring PyTorch or allocating GPU memory when mirroring LoRA keys
or auditing tensor bytes, shapes, dtypes, and SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TensorRecord:
    dtype: str
    shape: tuple[int, ...]
    data: bytes


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_safetensors(path: Path) -> tuple[dict[str, TensorRecord], dict[str, str]]:
    """Read a `.safetensors` file into raw `TensorRecord` entries and `__metadata__`."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError(f"Corrupted safetensors header length in {path}")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    metadata = dict(header.get("__metadata__", {}))
    tensors: dict[str, TensorRecord] = {}
    body = raw[header_end:]
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if start < 0 or end < start or end > len(body):
            raise ValueError(f"Invalid tensor byte offsets for {name}: {(start, end)}")
        tensors[name] = TensorRecord(
            dtype=str(info["dtype"]),
            shape=tuple(int(dim) for dim in info["shape"]),
            data=body[start:end],
        )
    return tensors, metadata


def serialize_safetensors(
    tensors: Mapping[str, TensorRecord],
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Deterministically serialize `TensorRecord` entries into safetensors wire format."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        record = tensors[name]
        end = offset + len(record.data)
        header[name] = {
            "dtype": record.dtype,
            "shape": list(record.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(record.data)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def write_safetensors(
    path: Path,
    tensors: Mapping[str, TensorRecord],
    metadata: Mapping[str, str] | None = None,
) -> str:
    """Atomically write a safetensors file, round-trip verify every tensor, and return SHA-256."""
    target = Path(path)
    payload = serialize_safetensors(tensors, metadata=metadata)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(target)

    restored, _ = read_safetensors(target)
    if set(restored) != set(tensors):
        raise AssertionError("Reloaded safetensors key set mismatch")
    for name, expected in tensors.items():
        actual = restored[name]
        if actual.dtype != expected.dtype or actual.shape != expected.shape or actual.data != expected.data:
            raise AssertionError(f"Round-trip verification failed for tensor: {name}")
    return sha256_bytes(payload)
