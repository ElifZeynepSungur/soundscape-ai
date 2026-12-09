"""SHA-256 ile dosya bütünlüğü (sorumlu: 1. kişi).

Özet her zaman ÖZGÜN baytlardan, hiçbir dönüştürme yapılmadan önce alınır;
böylece rapordaki özet tam olarak kullanıcının verdiği dosyayı tanımlar.
"""

from __future__ import annotations

import hashlib
import hmac
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

_CHUNK = 1 << 20  # 1 MiB: büyük dosyaların tamamı belleğe alınmaz, parça parça okunur


def sha256_bytes(data: bytes) -> str:
    """Bellekteki baytların SHA-256 özeti, onaltılık yazımla (ör. Streamlit'e yüklenen dosya)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Bir dosyanın SHA-256 özeti, onaltılık yazımla; dosya parça parça okunur."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify_file(path: str | Path, expected_sha256: str) -> bool:
    """Dosya daha önce kaydedilen özetle hâlâ aynıysa True."""
    return hmac.compare_digest(sha256_file(path), expected_sha256.lower())


def find_duplicates(paths: Iterable[str | Path]) -> dict[str, list[Path]]:
    """Bayt bayt aynı olan dosyaları gruplar. Yalnızca birden fazla görülen özetleri döndürür.

    Veri hazırlanırken tekrarlanan kayıtları ayıklamak için kullanılır.
    """
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        groups[sha256_file(p)].append(Path(p))
    return {h: ps for h, ps in groups.items() if len(ps) > 1}
