"""Download the TUT Acoustic Scenes 2017 development set (owner: Person 1).

Only the clips of our five classes are fetched. The ten audio zips are read
remotely with HTTP range requests, so about 3.6 GB is downloaded instead of
10.7 GB. Every clip is checked against the CRC-32 stored in its zip, and the
small metadata zips against the MD5 published by Zenodo.

Zenodo limits the speed of a single connection (~0.25 MB/s measured), so
clips are fetched over ``WORKERS`` parallel connections (~1.6 MB/s with 4).

Run:  python -m soundscape.data.download
Re-running resumes: clips already on disk with the right size are skipped.

Dataset licence: non-commercial use only (see the EULA in the doc zip).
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
MAX_GROUP_BYTES = 64 << 20  # largest single range request
TAIL_BYTES = 1 << 20  # end of a zip: central directory lives here
WORKERS = 4  # parallel connections; more did not help in tests


# --- HTTP ------------------------------------------------------------------------
def http_get(url: str, headers: dict[str, str] | None = None, retries: int = 6,
             timeout: float = 120) -> bytes:
    """GET with retries and exponential back-off (honours HTTP 429 Retry-After)."""
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers=hdrs), timeout=timeout) as resp:
                if "Range" in hdrs and resp.status != 206:
                    raise OSError(f"server ignored the range request (HTTP {resp.status})")
                return resp.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            wait = float(exc.headers.get("Retry-After") or 2 ** (attempt + 2))
        except (URLError, OSError, TimeoutError, http.client.HTTPException):
            if attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 2)
        print(f"  network problem, retrying in {wait:.0f} s...", flush=True)
        time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch_record() -> dict[str, dict]:
    """File name -> {"size", "md5", "url"} from the Zenodo record."""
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
    """Seekable, read-only view of a remote file built on HTTP range requests.

    ``zipfile`` can open it like a local file; only the bytes actually read
    are downloaded.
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
        """Download bytes [start, end) in one request and keep them in memory."""
        data = http_get(self.url, {"Range": f"bytes={start}-{end - 1}"})
        if len(data) != end - start:
            raise OSError(f"expected {end - start} bytes, got {len(data)}")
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


# --- Small files -----------------------------------------------------------------
def safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a zip, refusing any member that would land outside ``dest``."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"unsafe path in {zip_path.name}: {member.filename}")
            zf.extract(member, dest)


def download_metadata(record: dict[str, dict] | None = None) -> None:
    """Fetch and unpack meta / error / doc zips (MD5-verified) into RAW_DIR."""
    record = record or fetch_record()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        path = ARCHIVE_DIR / name
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != record[name]["md5"]:
            data = http_get(record[name]["url"])
            if hashlib.md5(data).hexdigest() != record[name]["md5"]:
                raise OSError(f"MD5 mismatch for {name}")
            path.write_bytes(data)
        safe_extract(path, RAW_DIR)
        print(f"ok  {name}", flush=True)


# --- Audio -----------------------------------------------------------------------
def extract_member(span: bytes, span_start: int, info: zipfile.ZipInfo) -> bytes:
    """Decode one zip member from downloaded bytes and verify size and CRC-32."""
    off = info.header_offset - span_start
    header = span[off : off + 30]
    if header[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"no local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = off + 30 + name_len + extra_len
    raw = span[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise NotImplementedError(f"compression {info.compress_type} in {info.filename}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise zipfile.BadZipFile(f"size/CRC mismatch for {info.filename}")
    return data


def _fetch_group(url: str, group: list[tuple], attempts: int = 3) -> tuple[int, int]:
    """Download one contiguous run of wanted members and write them to disk."""
    start, end = group[0][1], group[-1][2]
    for attempt in range(attempts):
        span = http_get(url, {"Range": f"bytes={start}-{end - 1}"})
        try:
            if len(span) != end - start:
                raise zipfile.BadZipFile(f"expected {end - start} bytes, got {len(span)}")
            for info, _, _, dest in group:
                data = extract_member(span, start, info)
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            return len(group), len(span)
        except (zipfile.BadZipFile, zlib.error):
            if attempt == attempts - 1:
                raise
    raise RuntimeError("unreachable")


def download_members(
    url: str, size: int, wanted: set[str], out_dir: Path, workers: int = WORKERS
) -> dict[str, int]:
    """Copy the wanted clips (matched by file name) out of a remote zip."""
    remote = RemoteFile(url, size)
    remote.prefetch(max(0, size - TAIL_BYTES), size)
    with zipfile.ZipFile(remote) as zf:  # only the central directory is read here
        infos = sorted(zf.infolist(), key=lambda i: i.header_offset)
        ends = [i.header_offset for i in infos[1:]] + [zf.start_dir]

    stats = {"saved": 0, "skipped": 0, "bytes_downloaded": remote.bytes_downloaded, "requests": 1}
    todo = []  # (info, start, end, dest)
    for info, end in zip(infos, ends):
        name = Path(info.filename).name  # never trust directories inside the zip
        if info.is_dir() or name not in wanted:
            continue
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size == info.file_size:
            stats["skipped"] += 1
            continue
        todo.append((info, info.header_offset, end, dest))

    groups: list[list[tuple]] = []  # neighbouring clips -> one request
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
            except Exception as exc:  # keep going; a re-run resumes the gaps
                stats["failed"] = stats.get("failed", 0) + 1
                print(f"  group failed ({type(exc).__name__}: {exc})", flush=True)
                continue
            stats["saved"] += n_clips
            stats["bytes_downloaded"] += n_bytes
            stats["requests"] += 1
            if done % 10 == 0 or done == len(futures):
                rate = stats["bytes_downloaded"] / 1e6 / max(time.perf_counter() - started, 1e-9)
                print(f"  {stats['saved']}/{len(todo)} clips, "
                      f"{stats['bytes_downloaded'] / 1e9:.2f} GB, {rate:.2f} MB/s", flush=True)
    if stats["skipped"]:
        print(f"  {stats['skipped']} clips already on disk", flush=True)
    return stats


def download_dataset(classes: list[str] = CLASSES) -> dict:
    """Metadata + the audio clips of ``classes``. Returns a summary (also logged)."""
    from soundscape.data.organize import read_meta  # avoid import cycle

    record = fetch_record()
    download_metadata(record)
    meta = read_meta(TUT_DIR / "meta.txt")
    wanted = set(meta.loc[meta["label"].isin(classes), "file"].map(lambda p: Path(p).name))
    print(f"{len(wanted)} clips wanted for {len(classes)} classes", flush=True)

    audio_dir = TUT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    per_zip = {}
    for i, name in enumerate(AUDIO_ZIPS, 1):
        print(f"[{i}/{len(AUDIO_ZIPS)}] {name}", flush=True)
        per_zip[name] = download_members(record[name]["url"], record[name]["size"], wanted, audio_dir)

    missing = sorted(w for w in wanted if not (audio_dir / w).exists())
    if missing:
        print(f"{len(missing)} clips missing: run this command again to resume", flush=True)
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
    print(f"done: {len(wanted) - len(missing)}/{len(wanted)} clips, "
          f"{summary['bytes_downloaded'] / 1e9:.2f} GB downloaded", flush=True)
    return summary


if __name__ == "__main__":
    download_dataset()
