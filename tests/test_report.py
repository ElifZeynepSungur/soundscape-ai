"""Presentation helpers, chart data, PDF report and in-memory analysis (Person 3)."""

from types import SimpleNamespace

import numpy as np
import pytest

from soundscape.audio.preprocess import AudioError, split_into_clips
from soundscape.engine import analyze_bytes, analyze_file
from soundscape.report import plots
from soundscape.report.pdf_report import build_pdf_report
from soundscape.report.presentation import (
    all_findings,
    fmt_duration,
    fmt_percent,
    fmt_size,
    metadata_rows,
    window_label,
)


# --- Formatting -----------------------------------------------------------------------
def test_number_formats():
    assert fmt_percent(0.814) == "%81"
    assert fmt_size(900) == "900 bayt"
    assert fmt_size(1536) == "1.5 KB"
    assert fmt_size(3 * 1024**2) == "3.0 MB"
    assert fmt_duration(9.5) == "9.5 sn"
    assert fmt_duration(75) == "1 dk 15 sn"


@pytest.mark.parametrize(("duration", "labels"), [
    (25.0, ["0-10 sn", "10-20 sn", "20-25 sn"]),  # remainder >= 5 s is its own window
    (23.0, ["0-10 sn", "10-20 sn"]),  # shorter remainder is dropped
    (7.0, ["0-7 sn"]),  # one window shorter than 10 s
])
def test_window_labels_follow_split_into_clips(duration, labels):
    n = len(split_into_clips(np.zeros(int(duration * 100)), sr=100))
    assert [window_label(i, duration) for i in range(n)] == labels


def test_metadata_rows_are_readable(make_wav):
    meta = analyze_file(make_wav(), predict=False).metadata
    rows = dict(metadata_rows(meta))
    assert rows["Örnekleme hızı"] == "44100 Hz"
    assert rows["Kanal"] == "2 (stereo)"
    assert rows["Gerçek biçim (dosya imzası)"] == "WAV"
    assert rows["Başlıktaki boyut doğru mu"] == "Evet"


def test_warnings_come_first():
    result = SimpleNamespace(
        forensic_findings=[{"code": "lossy_format", "severity": "info", "message": "b"}],
        quality_flags=[{"code": "clipping", "message": "a"}],
    )
    assert [f["code"] for f in all_findings(result)] == ["clipping", "lossy_format"]


# --- Chart data -----------------------------------------------------------------------
def test_envelope_keeps_peaks_and_limits_points():
    y = np.zeros(1_000_000, dtype=np.float32)
    y[123_456] = 0.9
    y[654_321] = -0.7
    t, lo, hi = plots.waveform_envelope(y, sr=22_050)
    assert len(t) <= plots.MAX_POINTS
    assert hi.max() == pytest.approx(0.9) and lo.min() == pytest.approx(-0.7)
    assert t[-1] <= len(y) / 22_050


def test_short_signal_is_not_reduced():
    y = np.linspace(-1, 1, 100, dtype=np.float32)
    t, lo, hi = plots.waveform_envelope(y, sr=100)
    assert len(t) == 100 and np.array_equal(lo, y)


def test_pool_frames_averages_columns():
    S = np.arange(30, dtype=float).reshape(3, 10)
    pooled, times = plots.pool_frames(S, np.arange(10, dtype=float), max_frames=5)
    assert pooled.shape == (3, 5)
    assert pooled[0, 0] == pytest.approx(0.5) and times[0] == pytest.approx(0.5)


def test_charts_of_a_long_recording_stay_small():
    sr = 22_050
    y = 0.1 * np.random.default_rng(0).standard_normal(sr * 90).astype(np.float32)
    spec = plots.spectrogram_figure(y, sr)
    assert len(spec.data[0].x) <= plots.MAX_FRAMES
    assert len(plots.mfcc_figure(y, sr).data[0].x) <= plots.MAX_FRAMES
    assert len(plots.waveform_figure(y, sr).data[0].x) <= plots.MAX_POINTS


# --- In-memory analysis and PDF -------------------------------------------------------
def test_analyze_bytes_matches_analyze_file(make_wav):
    path = make_wav(seconds=12)
    from_bytes = analyze_bytes(path.read_bytes(), "kayıt.wav", predict=False)
    from_file = analyze_file(path, predict=False)
    assert from_bytes.sha256 == from_file.sha256
    assert from_bytes.file_name == "kayıt.wav"
    assert "modified_utc" not in from_bytes.metadata  # the temp copy's time is meaningless


@pytest.mark.parametrize("data", [b"", b"not audio at all" * 50])
def test_analyze_bytes_rejects_unusable_input(data):
    with pytest.raises(AudioError):
        analyze_bytes(data, "bozuk.wav")


def _page_count(pdf: bytes) -> int:
    return pdf.count(b"/Type /Page") - pdf.count(b"/Type /Pages")


def test_pdf_report(make_wav, tmp_path):
    path = make_wav(name="şehir_kaydı.wav", kind="noise", seconds=25)
    result = analyze_file(path, model_path=tmp_path / "missing.joblib")
    pdf = build_pdf_report(result)
    assert pdf.startswith(b"%PDF")
    assert _page_count(pdf) >= 2
    assert b"DejaVu" in pdf  # Unicode font embedded for Turkish letters


def test_pdf_report_without_prediction(make_wav):
    pdf = build_pdf_report(analyze_file(make_wav(), predict=False))
    assert pdf.startswith(b"%PDF")


def test_colour_ranges_keep_contrast():
    from soundscape.report.plots import db_range, mfcc_limit

    S = np.linspace(-80, 0, 1000).reshape(10, 100)
    lo, hi = db_range(S)
    assert hi == 0 and -80 < lo < -70  # the quietest 5 % share one colour
    M = np.ones((39, 50))
    M[0] = 200.0  # coefficient 1 dwarfs the others
    assert mfcc_limit(M) == 1.0
    assert mfcc_limit(np.zeros((39, 5))) == 1.0  # silence: no zero-width scale


def test_scene_theme_covers_every_class():
    from soundscape.config import CLASSES
    from soundscape.report.presentation import SCENE_HINTS_TR, SCENE_THEME, scene_theme

    assert set(SCENE_THEME) == set(CLASSES) == set(SCENE_HINTS_TR)
    assert scene_theme("unknown")["accent"].startswith("#")
