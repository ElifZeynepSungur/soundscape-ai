import json

import pytest

from soundscape.audio.preprocess import AudioError
from soundscape.config import SAMPLE_RATE
from soundscape.engine import analyze_file, main


def test_full_analysis(make_wav, tmp_path):
    result = analyze_file(make_wav(seconds=3.0, sr=44_100), model_path=tmp_path / "missing.joblib")
    assert len(result.sha256) == 64
    assert result.metadata["sample_rate"] == 44_100
    assert result.signal["sample_rate"] == 44_100  # kalite, dosyanın kendi örnekleme hızında ölçülür
    assert result.sr == SAMPLE_RATE and abs(len(result.y) - 3 * SAMPLE_RATE) < 50
    assert result.spectral["dominant_frequencies"][0]["hz"] == pytest.approx(440, abs=25)
    assert result.spectral["cutoff_hz"] is None
    assert result.forensic_findings == []
    assert result.prediction["is_demo"] is True


def test_result_is_json_serialisable_without_signal(make_wav):
    data = json.loads(analyze_file(make_wav(), predict=False).to_json())
    assert "y" not in data
    assert data["prediction"] is None
    assert data["file_name"] == "tone.wav"


def test_upload_copy_uses_original_name(make_wav):
    result = analyze_file(make_wav(), original_name="kayit.wav", include_filesystem=False, predict=False)
    assert result.file_name == "kayit.wav"
    assert "modified_utc" not in result.metadata


def test_unusable_audio_raises(make_wav):
    with pytest.raises(AudioError):
        analyze_file(make_wav(kind="silence"))


def test_cli_writes_report(make_wav, tmp_path):
    out = tmp_path / "report.json"
    main([str(make_wav()), "--no-predict", "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["signal"]["peak_dbfs"] < 0
