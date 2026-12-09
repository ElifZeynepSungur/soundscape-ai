"""TUT Acoustic Scenes 2017 geliştirme veri setini indirme (sorumlu: 1. kişi).

Yalnızca bizim beş sınıfımıza ait kayıtlar indirilir. On ses zip dosyası
uzaktan, HTTP aralık (range) istekleriyle okunur; böylece 10,7 GB yerine
yaklaşık 3,6 GB indirilir. Her kayıt zip içinde saklanan CRC-32 değeriyle,
küçük metadata zip'leri de Zenodo'nun yayımladığı MD5 değeriyle doğrulanır.

Zenodo tek bir bağlantının hızını sınırlıyor (ölçülen ~0,25 MB/sn); bu yüzden
kayıtlar ``WORKERS`` kadar paralel bağlantıyla indirilir (4 bağlantıyla ~1,6 MB/sn).

Çalıştırma:  python -m soundscape.data.download
Yeniden çalıştırınca kaldığı yerden devam eder: diskte doğru boyutta olan
kayıtlar atlanır.

Veri seti lisansı: yalnızca ticari olmayan kullanım (doc zip'indeki EULA'ya bakın).
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import struct
import time
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from soundscape.config import CLASSES, RAW_DIR, TUT_DIR

RECORD_ID = "400515"
RECORD_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
PREFIX = "TUT-acoustic-scenes-2017-development"
SMALL_FILES = [f"{PREFIX}.meta.zip", f"{PREFIX}.error.zip", f"{PREFIX}.doc.zip"]
AUDIO_ZIPS = [f"{PREFIX}.audio.{i}.zip" for i in range(1, 11)]
ARCHIVE_DIR = RAW_DIR / "_archives"
LOG_PATH = RAW_DIR / "download_log.json"

USER_AGENT = "soundscape-ai-downloader/0.1"
MAX_GROUP_BYTES = 64 << 20  # tek bir aralık isteğinin en büyük boyutu
TAIL_BYTES = 1 << 20  # zip'in sonu: içindekiler listesi (merkezi dizin) burada
WORKERS = 4  # paralel bağlantı sayısı; denemelerde daha fazlası hızlandırmadı


# --- HTTP ------------------------------------------------------------------------
def http_get(url: str, headers: dict[str, str] | None = None, retries: int = 6,
             timeout: float = 120) -> bytes:
    """Hata olursa giderek artan bekleme süreleriyle yeniden deneyen GET (HTTP 429 Retry-After'a uyar)."""
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers=hdrs), timeout=timeout) as resp:
                if "Range" in hdrs and resp.status != 206:
                    raise OSError(f"sunucu aralık isteğini dikkate almadı (HTTP {resp.status})")
                return resp.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            wait = float(exc.headers.get("Retry-After") or 2 ** (attempt + 2))
        except (URLError, OSError, TimeoutError, http.client.HTTPException):
            if attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 2)
        print(f"  ağ sorunu, {wait:.0f} sn sonra yeniden deneniyor...", flush=True)
        time.sleep(wait)
    raise RuntimeError("buraya hiç ulaşılmamalı")


def fetch_record() -> dict[str, dict]:
    """Zenodo kaydından dosya adı -> {"size", "md5", "url"} sözlüğü."""
    record = json.loads(http_get(RECORD_URL))
    return {
        f["key"]: {
            "size": int(f["size"]),
            "md5": f["checksum"].removeprefix("md5:"),
            "url": f["links"]["self"],
        }
        for f in record["files"]
    }


class RemoteFile(io.RawIOBase):
    """Uzaktaki bir dosyanın, HTTP aralık istekleriyle kurulan salt okunur görünümü.

    ``zipfile`` bunu yerel bir dosya gibi açabilir; yalnızca gerçekten okunan
    baytlar indirilir.
    """

    MIN_FETCH = 256 << 10
    MAX_SPANS = 3

    def __init__(self, url: str, size: int):
        super().__init__()
        self.url, self.size, self.pos = url, size, 0
        self._spans: OrderedDict[int, bytes] = OrderedDict()
        self.bytes_downloaded = 0
        self.n_requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def prefetch(self, start: int, end: int) -> None:
        """[start, end) aralığındaki baytları tek istekte indirir ve bellekte tutar."""
        data = http_get(self.url, {"Range": f"bytes={start}-{end - 1}"})
        if len(data) != end - start:
            raise OSError(f"{end - start} bayt bekleniyordu, {len(data)} bayt geldi")
        self.bytes_downloaded += len(data)
        self.n_requests += 1
        self._spans[start] = data
        while len(self._spans) > self.MAX_SPANS:
            self._spans.popitem(last=False)

    def _span_at(self, pos: int) -> tuple[int, bytes] | None:
        for start, data in self._spans.items():
            if start <= pos < start + len(data):
                return start, data
        return None

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            hit = self._span_at(self.pos)
            if hit is None:
                self.prefetch(self.pos, min(self.size, self.pos + max(n, self.MIN_FETCH)))
                continue
            start, data = hit
            chunk = data[self.pos - start : self.pos - start + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


# --- Küçük dosyalar --------------------------------------------------------------
def safe_extract(zip_path: Path, dest: Path) -> None:
    """Zip'i açar; ``dest`` klasörünün dışına yazılacak her dosyayı reddeder."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"{zip_path.name} içinde güvensiz yol: {member.filename}")
            zf.extract(member, dest)


def download_metadata(record: dict[str, dict] | None = None) -> None:
    """meta / error / doc zip'lerini indirir (MD5 ile doğrulanmış) ve RAW_DIR içine açar."""
    record = record or fetch_record()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        path = ARCHIVE_DIR / name
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != record[name]["md5"]:
            data = http_get(record[name]["url"])
            if hashlib.md5(data).hexdigest() != record[name]["md5"]:
                raise OSError(f"{name} için MD5 uyuşmuyor")
            path.write_bytes(data)
        safe_extract(path, RAW_DIR)
        print(f"ok  {name}", flush=True)


# --- Ses kayıtları ---------------------------------------------------------------
def extract_member(span: bytes, span_start: int, info: zipfile.ZipInfo) -> bytes:
    """İndirilen baytlardan zip içindeki bir dosyayı çözer; boyutunu ve CRC-32 değerini doğrular."""
    off = info.header_offset - span_start
    header = span[off : off + 30]
    if header[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"{info.filename} için yerel başlık yok")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = off + 30 + name_len + extra_len
    raw = span[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise NotImplementedError(f"{info.filename} içinde desteklenmeyen sıkıştırma: {info.compress_type}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise zipfile.BadZipFile(f"{info.filename} için boyut/CRC uyuşmuyor")
    return data


def _fetch_group(url: str, group: list[tuple], attempts: int = 3) -> tuple[int, int]:
    """İstenen ve art arda duran kayıtlardan oluşan bir grubu indirir ve diske yazar."""
    start, end = group[0][1], group[-1][2]
    for attempt in range(attempts):
        span = http_get(url, {"Range": f"bytes={start}-{end - 1}"})
        try:
            if len(span) != end - start:
                raise zipfile.BadZipFile(f"{end - start} bayt bekleniyordu, {len(span)} bayt geldi")
            for info, _, _, dest in group:
                data = extract_member(span, start, info)
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            return len(group), len(span)
        except (zipfile.BadZipFile, zlib.error):
            if attempt == attempts - 1:
                raise
    raise RuntimeError("buraya hiç ulaşılmamalı")


def download_members(
    url: str, size: int, wanted: set[str], out_dir: Path, workers: int = WORKERS
) -> dict[str, int]:
    """Uzaktaki bir zip'ten istenen kayıtları (dosya adına göre eşleşen) çıkarıp kopyalar."""
    remote = RemoteFile(url, size)
    remote.prefetch(max(0, size - TAIL_BYTES), size)
    with zipfile.ZipFile(remote) as zf:  # burada yalnızca içindekiler listesi okunur
        infos = sorted(zf.infolist(), key=lambda i: i.header_offset)
        ends = [i.header_offset for i in infos[1:]] + [zf.start_dir]

    stats = {"saved": 0, "skipped": 0, "bytes_downloaded": remote.bytes_downloaded, "requests": 1}
    todo = []  # (bilgi, başlangıç, bitiş, hedef dosya)
    for info, end in zip(infos, ends):
        name = Path(info.filename).name  # zip içindeki klasör yollarına asla güvenme
        if info.is_dir() or name not in wanted:
            continue
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size == info.file_size:
            stats["skipped"] += 1
            continue
        todo.append((info, info.header_offset, end, dest))

    groups: list[list[tuple]] = []  # yan yana duran kayıtlar -> tek istek
    for item in todo:
        if groups and groups[-1][-1][2] == item[1] and item[2] - groups[-1][0][1] <= MAX_GROUP_BYTES:
            groups[-1].append(item)
        else:
            groups.append([item])

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch_group, url, g) for g in groups]
        for done, future in enumerate(as_completed(futures), 1):
            try:
                n_clips, n_bytes = future.result()
            except Exception as exc:  # devam et; yeniden çalıştırınca eksikler tamamlanır
                stats["failed"] = stats.get("failed", 0) + 1
                print(f"  grup indirilemedi ({type(exc).__name__}: {exc})", flush=True)
                continue
            stats["saved"] += n_clips
            stats["bytes_downloaded"] += n_bytes
            stats["requests"] += 1
            if done % 10 == 0 or done == len(futures):
                rate = stats["bytes_downloaded"] / 1e6 / max(time.perf_counter() - started, 1e-9)
                print(f"  {stats['saved']}/{len(todo)} kayıt, "
                      f"{stats['bytes_downloaded'] / 1e9:.2f} GB, {rate:.2f} MB/sn", flush=True)
    if stats["skipped"]:
        print(f"  {stats['skipped']} kayıt zaten diskte", flush=True)
    return stats


def download_dataset(classes: list[str] = CLASSES) -> dict:
    """Metadata ve ``classes`` sınıflarının ses kayıtları. Bir özet döndürür (özet dosyaya da yazılır)."""
    from soundscape.data.organize import read_meta  # döngüsel içe aktarmayı önlemek için burada

    record = fetch_record()
    download_metadata(record)
    meta = read_meta(TUT_DIR / "meta.txt")
    wanted = set(meta.loc[meta["label"].isin(classes), "file"].map(lambda p: Path(p).name))
    print(f"{len(classes)} sınıf için {len(wanted)} kayıt indirilecek", flush=True)

    audio_dir = TUT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    per_zip = {}
    for i, name in enumerate(AUDIO_ZIPS, 1):
        print(f"[{i}/{len(AUDIO_ZIPS)}] {name}", flush=True)
        per_zip[name] = download_members(record[name]["url"], record[name]["size"], wanted, audio_dir)

    missing = sorted(w for w in wanted if not (audio_dir / w).exists())
    if missing:
        print(f"{len(missing)} kayıt eksik: devam etmek için bu komutu yeniden çalıştırın", flush=True)
    summary = {
        "source": f"https://doi.org/10.5281/zenodo.{RECORD_ID}",
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classes": list(classes),
        "clips_wanted": len(wanted),
        "clips_missing": missing,
        "bytes_downloaded": sum(s["bytes_downloaded"] for s in per_zip.values()),
        "per_zip": per_zip,
    }
    LOG_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"bitti: {len(wanted) - len(missing)}/{len(wanted)} kayıt, "
          f"{summary['bytes_downloaded'] / 1e9:.2f} GB indirildi", flush=True)
    return summary


if __name__ == "__main__":
    download_dataset()
