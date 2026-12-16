"""Ses dosyası metadata'sı ve adli kontroller (sorumlu: 1. kişi).

``read_metadata`` dosyanın kendisi hakkında söylediklerini toplar: dosya
imzası, teknik özellikler, gömülü etiketler, WAV bölümlerinin listesi ve
Yayın WAV (bext) kaynak alanları. ``forensic_findings`` bunlardan temkinli,
okunabilir gözlemler çıkarır. Bunlar ipucudur, asla kesin kanıt değildir.
"""

from __future__ import annotations

import os
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mutagen
import soundfile as sf

STANDARD_SAMPLE_RATES = {
    8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000,
}
LOSSY_CONTAINERS = {"mp3", "ogg", "m4a"}
EXTENSION_ALIASES = {"wave": "wav", "oga": "ogg", "opus": "ogg", "aif": "aiff", "aifc": "aiff",
                     "mp4": "m4a", "aac": "m4a"}
EDITING_SOFTWARE = (
    "audacity", "adobe", "audition", "lavf", "lavc", "ffmpeg", "sox", "reaper", "garageband",
    "logic pro", "wavepad", "ocenaudio", "goldwave", "sound forge", "izotope", "pro tools",
    "cubase", "fl studio",
)
_MAX_CHUNKS = 256
_MAX_PARSED_CHUNK = 1 << 20


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def _tags_to_dict(tags: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        items = tags.items()
    except AttributeError:
        items = list(tags)
    for key, value in items:
        if isinstance(value, list):
            value = ", ".join(map(str, value))
        out[str(key)] = str(value)[:200]
    return out


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("latin-1", "replace").strip()


# --- Dosya biçimi ---------------------------------------------------------------------
def detect_container(path: str | Path) -> str | None:
    """Dosyanın gerçek biçimi, uzantısına bakılmadan ilk baytlarından ("sihirli sayılar") bulunur."""
    with open(path, "rb") as f:
        head = f.read(12)
    if head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    if head[4:8] == b"ftyp":
        return "m4a"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    return None


def read_riff_chunks(path: str | Path) -> dict[str, Any]:
    """WAV bölümlerinin listesi, LIST/INFO etiketleri ve Yayın WAV (bext) alanları.

    Ses verisinin kendisi atlanır, hiç okunmaz. ``size_matches`` başlıkta
    yazan boyutu gerçek dosya boyutuyla karşılaştırır: uyuşmazlık, dosyanın
    kesildiğini ya da sonuna veri eklendiğini gösterir.
    """
    out: dict[str, Any] = {"chunks": [], "info": {}, "bext": {}, "size_matches": None}
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            return out
        file_size = os.fstat(f.fileno()).st_size
        if head[:4] == b"RIFF":
            out["size_matches"] = struct.unpack("<I", head[4:8])[0] + 8 == file_size
        for _ in range(_MAX_CHUNKS):
            header = f.read(8)
            if len(header) < 8:
                break
            chunk_id = header[:4].decode("latin-1")
            size = struct.unpack("<I", header[4:])[0]
            start = f.tell()
            out["chunks"].append({"id": chunk_id, "size": size})
            if chunk_id == "LIST" and size <= _MAX_PARSED_CHUNK:
                data = f.read(size)
                if data[:4] == b"INFO":
                    pos = 4
                    while pos + 8 <= len(data):
                        sub_id = data[pos : pos + 4].decode("latin-1")
                        sub_size = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
                        out["info"][sub_id] = _text(data[pos + 8 : pos + 8 + sub_size])[:200]
                        pos += 8 + sub_size + (sub_size & 1)
            elif chunk_id == "bext" and size <= _MAX_PARSED_CHUNK:
                data = f.read(size)
                out["bext"] = {
                    "description": _text(data[0:256]),
                    "originator": _text(data[256:288]),
                    "originator_reference": _text(data[288:320]),
                    "origination_date": _text(data[320:330]),
                    "origination_time": _text(data[330:338]),
                }
            next_pos = start + size + (size & 1)
            if next_pos > file_size:
                break
            f.seek(next_pos)
    return out


# --- Metadata --------------------------------------------------------------------------
def read_metadata(path: str | Path, include_filesystem: bool = True) -> dict[str, Any]:
    """Teknik özellikler, etiketler, biçim kontrolleri ve (istenirse) dosya sistemi zamanları.

    Okunabilen bir yol için hiçbir zaman hata fırlatmaz: sorunlar ``*_error``
    anahtarlarına yazılır, böylece uygulama bulabildiklerini yine de gösterir.

    Geçici kopyalar için (ör. yüklenen dosyalar) ``include_filesystem=False``
    verilir; onların zaman bilgileri özgün dosya hakkında bir şey söylemez.
    """
    p = Path(path)
    meta: dict[str, Any] = {"file_name": p.name, "extension": p.suffix.lower().lstrip(".")}

    st = p.stat()
    meta["file_size_bytes"] = st.st_size
    if include_filesystem:
        meta["modified_utc"] = _iso_utc(st.st_mtime)
        meta["ctime_utc"] = _iso_utc(st.st_ctime)  # Windows'ta oluşturulma, Linux'ta değişiklik zamanı

    meta["detected_container"] = detect_container(p)

    try:
        info = sf.info(str(p))
        meta.update(
            sample_rate=info.samplerate,
            channels=info.channels,
            duration_seconds=round(info.duration, 3),
            frames=info.frames,
            container=info.format,
            encoding=info.subtype,
        )
    except Exception as exc:
        meta["technical_error"] = f"{type(exc).__name__}: {exc}"

    tags: dict[str, str] = {}
    try:
        f = mutagen.File(p, easy=True)
        if f is not None and f.tags:
            tags.update(_tags_to_dict(f.tags))
    except Exception as exc:
        meta["tags_error"] = f"{type(exc).__name__}: {exc}"
    try:
        with sf.SoundFile(str(p)) as snd:
            tags.update({k: str(v)[:200] for k, v in snd.copy_metadata().items()})
    except Exception:
        pass  # okunamayan dosyalar zaten technical_error altında bildiriliyor
    meta["tags"] = tags

    if meta["detected_container"] == "wav":
        try:
            meta["riff"] = read_riff_chunks(p)
        except (OSError, struct.error) as exc:
            meta["riff_error"] = f"{type(exc).__name__}: {exc}"

    return meta


# --- Bulgular -------------------------------------------------------------------------
def _finding(code: str, severity: str, message: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def forensic_findings(meta: dict[str, Any], cutoff_hz: float | None = None) -> list[dict[str, str]]:
    """``read_metadata`` sonucundan temkinli gözlemler (Türkçe, kullanıcıya gösterilir).

    ``cutoff_hz``, sinyalin kendi örnekleme hızında çalıştırılan
    ``audio.spectral.spectral_cutoff`` fonksiyonundan gelir. Önem derecesi
    "warning" (uyarı) ya da "info" (bilgi) olur.
    """
    findings = []
    ext = EXTENSION_ALIASES.get(meta.get("extension", ""), meta.get("extension", ""))
    actual = meta.get("detected_container")
    sr = meta.get("sample_rate")

    if "technical_error" in meta:
        findings.append(_finding("unreadable_header", "warning",
                                 "Dosyanın teknik başlığı okunamadı; dosya bozuk olabilir."))
    if actual is None:
        findings.append(_finding("unknown_signature", "warning",
                                 "Dosya imzası tanınmadı; dosya bozuk ya da alışılmadık bir biçimde olabilir."))
    elif ext and actual != ext:
        findings.append(_finding(
            "extension_mismatch", "warning",
            f"Uzantı .{ext} ama içerik {actual.upper()} biçiminde. Dosya yeniden adlandırılmış olabilir.",
        ))

    if sr and sr not in STANDARD_SAMPLE_RATES:
        findings.append(_finding("unusual_sample_rate", "warning",
                                 f"Standart dışı örnekleme hızı ({sr} Hz): dosya dönüştürülmüş olabilir."))

    riff = meta.get("riff") or {}
    if riff.get("size_matches") is False:
        findings.append(_finding(
            "riff_size_mismatch", "warning",
            "WAV başlığındaki boyut gerçek dosya boyutuyla uyuşmuyor: dosya kesilmiş "
            "ya da sonuna veri eklenmiş olabilir.",
        ))

    text_fields = list((meta.get("tags") or {}).values()) + list(riff.get("info", {}).values())
    text_fields += list(riff.get("bext", {}).values())
    haystack = " ".join(text_fields).lower()
    for name in EDITING_SOFTWARE:
        if name in haystack:
            findings.append(_finding(
                "editing_software", "warning",
                f"Metadata'da düzenleme/dönüştürme yazılımı izi var ('{name}'): kayıt işlenmiş olabilir.",
            ))
            break

    if riff.get("bext", {}).get("originator"):
        bext = riff["bext"]
        findings.append(_finding(
            "bext_origin", "info",
            f"Yayın WAV (bext) kaynağı: {bext['originator']} "
            f"{bext.get('origination_date', '')} {bext.get('origination_time', '')}".strip(),
        ))

    if actual in LOSSY_CONTAINERS:
        findings.append(_finding("lossy_format", "info",
                                 "Kayıplı sıkıştırılmış biçim: özgün kayıt değil, kodlanmış bir kopya."))
    if cutoff_hz:
        if actual in LOSSY_CONTAINERS:
            findings.append(_finding("spectral_cutoff", "info",
                                     f"{cutoff_hz / 1000:.1f} kHz üstü kesilmiş (kayıplı biçim için beklenen durum)."))
        else:
            findings.append(_finding(
                "spectral_cutoff", "warning",
                f"{cutoff_hz / 1000:.1f} kHz üstünde keskin kesilme var: dosya daha önce kayıplı "
                "biçimde sıkıştırılmış ya da düşük örnekleme hızından yükseltilmiş olabilir.",
            ))
    return findings
