"""İndirme, düzenleme, rapor ve özellik tablosu; minyatür sahte bir veri seti üzerinde."""

import io
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from soundscape.audio.features import FEATURE_DIM
from soundscape.config import SAMPLE_RATE
from soundscape.data import download as dl
from soundscape.data.features_table import build_feature_table, load_feature_table
from soundscape.data.organize import assign_folds, build_manifest, read_folds, read_meta
from soundscape.data.validate import dataset_report, format_report
from soundscape.forensics.integrity import sha256_file

ROWS = [  # dosya, etiket, kayıt yeri
    ("a001_0_10.wav", "home", "a001"),  # sağlam
    ("a001_10_20.wav", "home", "a001"),  # sağlam
    ("b002_0_10.wav", "office", "b002"),  # sağlam
    ("b002_10_20.wav", "office", "b002"),  # bir öncekinin bayt bayt kopyası
    ("c003_0_10.wav", "metro_station", "c003"),  # kayıt hatası işaretlenmiş
    ("d004_0_10.wav", "forest_path", "d004"),  # sessiz
    ("e005_0_10.wav", "city_center", "e005"),  # listede var ama indirilmemiş
    ("f006_0_10.wav", "beach", "f006"),  # bizim sınıflarımızdan biri değil
]


def crlf(lines: list[str]) -> bytes:
    return "".join(line + "\r\n" for line in lines).encode()  # gerçek dosyalardaki gibi (CRLF satır sonu)


@pytest.fixture
def fake_tut(tmp_path):
    root = tmp_path / "TUT"
    audio = root / "audio"
    audio.mkdir(parents=True)

    def wav(name, seed=None):
        n = 3 * 44_100
        y = np.zeros(n) if seed is None else 0.1 * np.random.default_rng(seed).standard_normal(n)
        sf.write(audio / name, np.column_stack([y, y]), 44_100, subtype="PCM_24")

    for seed, name in enumerate(["a001_0_10.wav", "a001_10_20.wav", "b002_0_10.wav",
                                 "c003_0_10.wav", "f006_0_10.wav"], 1):
        wav(name, seed)
    shutil.copy(audio / "b002_0_10.wav", audio / "b002_10_20.wav")
    wav("d004_0_10.wav", seed=None)

    (root / "meta.txt").write_bytes(crlf([f"audio/{f}\t{l}\t{g}" for f, l, g in ROWS]))
    (root / "error.txt").write_bytes(crlf(["audio/c003_0_10.wav\t1.5\t3.0\terror"]))
    setup = root / "evaluation_setup"
    setup.mkdir()
    (setup / "fold1_evaluate.txt").write_bytes(crlf(["audio/a001_0_10.wav\thome", "audio/a001_10_20.wav\thome"]))
    (setup / "fold2_evaluate.txt").write_bytes(crlf(["audio/b002_0_10.wav\toffice", "audio/b002_10_20.wav\toffice"]))
    return root


@pytest.fixture
def manifest(fake_tut, tmp_path):
    path = tmp_path / "manifest.csv"
    build_manifest(fake_tut, tmp_path / "processed", path)
    return path


# --- Düzenleme ------------------------------------------------------------------------
def test_readers_strip_windows_line_endings(fake_tut):
    meta = read_meta(fake_tut / "meta.txt")
    assert meta.loc[0].tolist() == ["audio/a001_0_10.wav", "home", "a001"]
    assert read_folds(fake_tut / "evaluation_setup")["audio/b002_0_10.wav"] == 2


def test_manifest_statuses(fake_tut, tmp_path):
    m = build_manifest(fake_tut, tmp_path / "processed", tmp_path / "m.csv").set_index("source_file")
    assert len(m) == 7  # beach (plaj) bizim sınıflarımızdan biri değil
    status = m["status"].to_dict()
    assert status["audio/a001_0_10.wav"] == "ok"
    assert status["audio/b002_10_20.wav"] == "duplicate_of:audio/b002_0_10.wav"
    assert status["audio/c003_0_10.wav"] == "annotated_error"
    assert status["audio/d004_0_10.wav"].startswith("invalid")
    assert status["audio/e005_0_10.wav"] == "missing"
    assert m.loc["audio/c003_0_10.wav", "error_seconds"] == 1.5
    assert m.loc["audio/a001_0_10.wav", "fold"] == 1
    assert m.loc["audio/a001_0_10.wav", "fold_source"] == "official"
    assert m.loc["audio/e005_0_10.wav", "fold_source"] == "resolved_unlisted"
    assert m["fold"].min() >= 1


def test_fold_list_errors_are_resolved_per_location():
    # Gerçek veri setindeki hataların aynısı: bir kayıt yeri iki katmanda, biri hiçbir katmanda.
    meta = pd.DataFrame({
        "file": ["x1", "x2", "y1", "y2", "z1", "w1"],
        "label": ["home"] * 6,
        "group_id": ["X", "X", "Y", "Y", "Z", "W"],
    })
    folds = pd.Series([1, 1, 3, 4, 3, 4, 2], index=["x1", "x2", "y1", "y1", "y2", "y2", "z1"])
    out = assign_folds(meta, folds).set_index("file")
    assert out.loc["x1"].tolist() == [1, "official"]
    # Y: aday katman 3 ve 4'te henüz home kaydı yok -> küçük olan 3, İKİ kayıt için de
    assert out.loc[["y1", "y2"], "fold"].tolist() == [3, 3]
    assert out.loc["y1", "fold_source"] == "resolved_duplicate"
    # W: hiçbir yerde listelenmemiş -> en az home kaydı olan katman (4. katmanda hiç yok)
    assert out.loc["w1"].tolist() == [4, "resolved_unlisted"]


def test_processed_clip_is_standardised(fake_tut, tmp_path):
    m = build_manifest(fake_tut, tmp_path / "processed", tmp_path / "m.csv").set_index("source_file")
    row = m.loc["audio/a001_0_10.wav"]
    info = sf.info(row["path"])
    assert (info.samplerate, info.channels, info.subtype) == (SAMPLE_RATE, 1, "PCM_16")
    assert Path(row["path"]).parent.name == "home"
    assert row["sha256"] == sha256_file(row["path"])
    assert row["source_sha256"] == sha256_file(fake_tut / "audio" / "a001_0_10.wav")


def test_dataset_report(manifest):
    report = dataset_report(manifest)
    assert (report["n_total"], report["n_usable"]) == (7, 3)
    assert report["exclusions"] == {"duplicate_of": 1, "annotated_error": 1, "invalid": 1, "missing": 1}
    assert report["per_class"]["home"] == {"total": 2, "usable": 2, "locations": 1,
                                           "minutes": pytest.approx(0.1)}
    assert report["locations_in_several_folds"] == 0
    assert report["unknown_fold"] == 0
    assert report["fold_fixes"] == []  # kullanılabilir kayıtların hepsinin resmî katmanı vardı
    assert "| `home` | Ev | 2 | 2 | 1 |" in format_report(report)


def test_feature_table_from_manifest(manifest, tmp_path):
    table = load_feature_table(build_feature_table(manifest, tmp_path / "f.npz", n_jobs=1))
    assert table["X"].shape == (3, FEATURE_DIM)
    assert sorted(table["y"]) == ["home", "home", "office"]
    assert sorted(table["folds"]) == [1, 1, 2]
    assert np.all(np.isfinite(table["X"]))


# --- İndirme --------------------------------------------------------------------------
def make_zip(members: dict[str, bytes], compression: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def fake_server(monkeypatch):
    """Bellekteki veriyi ``http_get`` için sunar; Range (bayt aralığı) başlıklarına uyar."""
    blobs: dict[str, bytes] = {}

    def fake_get(url, headers=None, retries=6, timeout=120):
        data = blobs[url]
        rng = (headers or {}).get("Range")
        if rng is None:
            return data
        start, end = map(int, rng.removeprefix("bytes=").split("-"))
        return data[start : end + 1]

    monkeypatch.setattr(dl, "http_get", fake_get)
    monkeypatch.setattr(dl, "TAIL_BYTES", 4096)
    return blobs


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_download_only_wanted_members(fake_server, tmp_path, compression):
    rng = np.random.default_rng(0)
    members = {f"TUT/audio/clip{i}.wav": rng.bytes(5000 + i) for i in range(10)}
    blob = fake_server["zip"] = make_zip(members, compression)
    wanted = {"clip1.wav", "clip2.wav", "clip7.wav"}

    stats = dl.download_members("zip", len(blob), wanted, tmp_path, workers=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(wanted)
    for name in wanted:
        assert (tmp_path / name).read_bytes() == members[f"TUT/audio/{name}"]
    assert stats["saved"] == 3
    assert stats["requests"] == 3  # arşiv sonu + (kayıt 1 ve 2 birlikte) + kayıt 7
    assert stats["bytes_downloaded"] < 0.6 * len(blob)

    again = dl.download_members("zip", len(blob), wanted, tmp_path, workers=2)
    assert (again["saved"], again["skipped"]) == (0, 3)  # kaldığı yerden devam edebilir


def test_corrupted_member_is_rejected():
    blob = make_zip({"a.wav": b"x" * 1000}, zipfile.ZIP_STORED)
    info = zipfile.ZipFile(io.BytesIO(blob)).infolist()[0]
    bad = bytearray(blob)
    bad[info.header_offset + 30 + len("a.wav") + 10] ^= 0xFF
    assert dl.extract_member(blob, 0, info) == b"x" * 1000
    with pytest.raises(zipfile.BadZipFile):
        dl.extract_member(bytes(bad), 0, info)


def test_safe_extract_blocks_path_traversal(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        dl.safe_extract(evil, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
