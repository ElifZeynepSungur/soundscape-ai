import shutil
import struct

import numpy as np
import soundfile as sf

from conftest import synth
from soundscape.forensics.integrity import (
    find_duplicates,
    sha256_bytes,
    sha256_file,
    verify_file,
)
from soundscape.forensics.metadata import (
    detect_container,
    forensic_findings,
    read_metadata,
    read_riff_chunks,
)


def finding_codes(path, **kwargs):
    return {f["code"] for f in forensic_findings(read_metadata(path), **kwargs)}


def insert_chunk(path, chunk_id: bytes, payload: bytes) -> None:
    """WAVE başlığının hemen arkasına bir RIFF bölümü ekler ve RIFF boyutunu düzeltir."""
    data = path.read_bytes()
    chunk = chunk_id + struct.pack("<I", len(payload)) + payload + (b"\0" if len(payload) % 2 else b"")
    new = data[:12] + chunk + data[12:]
    path.write_bytes(new[:4] + struct.pack("<I", len(new) - 8) + new[8:])

ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_known_vector():
    assert sha256_bytes(b"abc") == ABC_SHA256


def test_sha256_file_matches_bytes(make_wav):
    path = make_wav()
    assert sha256_file(path) == sha256_bytes(path.read_bytes())


def test_verify_detects_modification(make_wav):
    path = make_wav()
    digest = sha256_file(path)
    assert verify_file(path, digest)
    assert verify_file(path, digest.upper())
    with open(path, "ab") as f:
        f.write(b"\x00")
    assert not verify_file(path, digest)


def test_find_duplicates(make_wav, tmp_path):
    a = make_wav("a.wav")
    b = tmp_path / "b.wav"
    shutil.copy(a, b)
    c = make_wav("c.wav", kind="noise")
    dups = find_duplicates([a, b, c])
    assert len(dups) == 1
    assert sorted(p.name for p in next(iter(dups.values()))) == ["a.wav", "b.wav"]


def test_read_metadata(make_wav):
    meta = read_metadata(make_wav(seconds=3.0, sr=44_100, channels=2))
    assert meta["sample_rate"] == 44_100
    assert meta["channels"] == 2
    assert abs(meta["duration_seconds"] - 3.0) < 0.01
    assert meta["encoding"] == "PCM_16"
    assert meta["extension"] == "wav"
    assert "modified_utc" in meta
    assert isinstance(meta["tags"], dict)


def test_read_metadata_without_filesystem_times(make_wav):
    meta = read_metadata(make_wav(), include_filesystem=False)
    assert "modified_utc" not in meta


def test_read_metadata_reports_unreadable_file(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    meta = read_metadata(bad)
    assert "technical_error" in meta
    assert meta["file_size_bytes"] == 9
    assert {"unreadable_header", "unknown_signature"} <= finding_codes(bad)


# --- Adli kontroller -----------------------------------------------------------------
def test_clean_wav_has_no_findings(make_wav):
    path = make_wav()
    assert detect_container(path) == "wav"
    assert read_riff_chunks(path)["size_matches"] is True
    assert finding_codes(path) == set()


def test_renamed_file_is_detected(make_wav, tmp_path):
    renamed = tmp_path / "kayit.mp3"
    shutil.copy(make_wav(), renamed)
    assert "extension_mismatch" in finding_codes(renamed)


def test_editing_software_tag_is_detected(tmp_path):
    path = tmp_path / "edited.wav"
    with sf.SoundFile(path, "w", samplerate=44_100, channels=1, subtype="PCM_16", format="WAV") as f:
        f.software = "Audacity 3.4.2"
        f.write(synth("sine", 2.0, 44_100))
    meta = read_metadata(path)
    assert "Audacity" in " ".join(meta["tags"].values()) + " ".join(meta["riff"]["info"].values())
    assert "editing_software" in finding_codes(path)


def test_appended_data_breaks_riff_size(make_wav):
    path = make_wav()
    with open(path, "ab") as f:
        f.write(b"\x00" * 10)
    assert "riff_size_mismatch" in finding_codes(path)


def test_bext_origin_is_read(make_wav):
    path = make_wav()
    payload = (
        b"Field recording".ljust(256, b"\0")
        + b"ZOOM H5".ljust(32, b"\0")
        + b"REF001".ljust(32, b"\0")
        + b"2026-05-01"
        + b"10:20:30"
    ).ljust(602, b"\0")
    insert_chunk(path, b"bext", payload)
    riff = read_riff_chunks(path)
    assert riff["size_matches"] is True
    assert riff["bext"]["originator"] == "ZOOM H5"
    assert riff["bext"]["origination_date"] == "2026-05-01"
    assert "bext_origin" in finding_codes(path)
    assert sf.info(str(path)).samplerate == 44_100  # hâlâ geçerli bir WAV


def test_unusual_sample_rate(tmp_path):
    path = tmp_path / "odd.wav"
    sf.write(path, synth("sine", 2.0, 12_345), 12_345, subtype="PCM_16")
    assert "unusual_sample_rate" in finding_codes(path)


def test_cutoff_severity_depends_on_format(make_wav):
    meta = read_metadata(make_wav())
    wav = {f["code"]: f["severity"] for f in forensic_findings(meta, cutoff_hz=8000.0)}
    assert wav == {"spectral_cutoff": "warning"}
    mp3_like = dict(meta, detected_container="mp3", extension="mp3")
    lossy = {f["code"]: f["severity"] for f in forensic_findings(mp3_like, cutoff_hz=16000.0)}
    assert lossy == {"lossy_format": "info", "spectral_cutoff": "info"}


def test_container_signatures(tmp_path):
    cases = {b"fLaC\0\0\0\0\0\0\0\0": "flac", b"OggS\0\0\0\0\0\0\0\0": "ogg",
             b"ID3\x04\0\0\0\0\0\0\0\0": "mp3", b"\xff\xfb\x90\0\0\0\0\0\0\0\0\0": "mp3",
             b"\0\0\0\x20ftypM4A ": "m4a"}
    for i, (head, expected) in enumerate(cases.items()):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(head + np.zeros(16, np.uint8).tobytes())
        assert detect_container(p) == expected
