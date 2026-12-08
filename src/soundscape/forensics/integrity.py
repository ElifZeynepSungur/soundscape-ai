"""SHA-256 file integrity (owner: Person 1).

Always hash the ORIGINAL bytes, before any conversion, so the hash in the
report identifies exactly the file the user supplied.
"""

from __future__ import annotations

import hashlib
import hmac
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

_CHUNK = 1 << 20  # 1 MiB: large files never have to fit in memory


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 digest of in-memory bytes (e.g. a Streamlit upload)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify_file(path: str | Path, expected_sha256: str) -> bool:
    """True if the file still matches a previously recorded hash."""
    return hmac.compare_digest(sha256_file(path), expected_sha256.lower())


def find_duplicates(paths: Iterable[str | Path]) -> dict[str, list[Path]]:
    """Group byte-identical files. Returns only hashes seen more than once.

    Used during data preparation to drop repeated recordings.
    """
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        groups[sha256_file(p)].append(Path(p))
    return {h: ps for h, ps in groups.items() if len(ps) > 1}
