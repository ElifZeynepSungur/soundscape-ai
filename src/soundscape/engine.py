"""Modüler ses analiz motoru (sorumlu: 1. kişi).

Tek bir çağrı bir dosya üzerinde bütün analizleri çalıştırır ve tek bir
sonuç nesnesi döndürür. Uygulama, PDF rapor ve komut satırı bunu kullanır:

    özgün baytların SHA-256 özeti
    -> metadata + adli bulgular
    -> sinyal kalitesi (dosyanın kendi örnekleme hızında)
    -> FFT / STFT spektral özet
    -> ortam tahmini (isteğe bağlı)

Çalıştırma:  python -m soundscape.engine dosya/yolu.wav [--no-predict] [--out rapor.json]

``analyze_bytes`` aynı işi yüklenen bir dosya ya da mikrofon kaydı için yapar.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from soundscape.audio.features import FEATURE_VERSION
from soundscape.audio.preprocess import AudioError, load_audio
from soundscape.audio.quality import quality_flags, signal_stats
from soundscape.audio.spectral import band_energy_ratios, dominant_frequencies, spectral_cutoff
from soundscape.config import SAMPLE_RATE
from soundscape.forensics.integrity import sha256_file
from soundscape.forensics.metadata import forensic_findings, read_metadata
from soundscape.models.predict import predict_signal

ENGINE_VERSION = f"1.0+features-{FEATURE_VERSION}"


@dataclass
class AnalysisResult:
    file_name: str
    sha256: str
    metadata: dict[str, Any]
    signal: dict[str, float]  # kendi örnekleme hızında seviye ve kusurlar
    quality_flags: list[dict[str, str]]
    spectral: dict[str, Any]  # baskın frekanslar, bant enerjileri, kesilme frekansı
    forensic_findings: list[dict[str, str]]
    prediction: dict[str, Any] | None
    engine_version: str = ENGINE_VERSION
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32), repr=False)
    sr: int = SAMPLE_RATE  # ``y`` sinyalinin örnekleme hızı (tek kanal, grafikler için)

    def to_dict(self) -> dict[str, Any]:
        """Sinyalin kendisi dışında her şey; JSON'a çevrilebilir."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "y"}

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str, **kwargs)


def analyze_file(
    path: str | Path,
    *,
    original_name: str | None = None,
    include_filesystem: bool = True,
    predict: bool = True,
    model_path: str | Path | None = None,
) -> AnalysisResult:
    """Bütün analizi çalıştırır. Ses kullanılamıyorsa ``AudioError`` fırlatır.

    ``path`` yüklenen bir dosyanın geçici kopyasıysa ``original_name`` ve
    ``include_filesystem=False`` verilir.
    """
    path = Path(path)
    digest = sha256_file(path)  # ilk iş, dosyaya hiçbir şey dokunmadan önce
    meta = read_metadata(path, include_filesystem=include_filesystem)
    if original_name:
        meta["file_name"] = original_name

    y_native, sr_native = load_audio(path, sr=None)
    stats = signal_stats(y_native, sr_native)
    cutoff = spectral_cutoff(y_native, sr_native)
    spectral = {
        "dominant_frequencies": dominant_frequencies(y_native, sr_native),
        "band_energy": band_energy_ratios(y_native, sr_native),
        "cutoff_hz": cutoff,
    }

    y = y_native
    if sr_native != SAMPLE_RATE:
        y = librosa.resample(y_native, orig_sr=sr_native, target_sr=SAMPLE_RATE)

    return AnalysisResult(
        file_name=meta["file_name"],
        sha256=digest,
        metadata=meta,
        signal=stats,
        quality_flags=quality_flags(stats),
        spectral=spectral,
        forensic_findings=forensic_findings(meta, cutoff),
        prediction=predict_signal(y, SAMPLE_RATE, model_path) if predict else None,
        y=y,
        sr=SAMPLE_RATE,
    )


def analyze_bytes(
    data: bytes,
    file_name: str,
    *,
    predict: bool = True,
    model_path: str | Path | None = None,
) -> AnalysisResult:
    """Bellekte tutulan bir yükleme ya da kayıt için ``analyze_file``.

    Baytlar aynı uzantılı geçici bir dosyaya yazılır (ses çözücüler biçimi
    uzantıdan anlar) ve iş bitince silinir. Geçici dosyanın zaman bilgileri
    raporlanmaz: onlar özgün dosyayı değil, kopyayı anlatır.
    """
    if not data:
        raise AudioError("Dosya boş.")
    suffix = Path(file_name).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        return analyze_file(
            tmp_path,
            original_name=Path(file_name).name,
            include_filesystem=False,
            predict=predict,
            model_path=model_path,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bir ses dosyasını analiz eder.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--no-predict", action="store_true", help="ortam tahminini atla")
    parser.add_argument("--out", type=Path, help="JSON raporunu bu dosyaya yaz")
    args = parser.parse_args(argv)

    result = analyze_file(args.path, predict=not args.no_predict)
    text = result.to_json(indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
