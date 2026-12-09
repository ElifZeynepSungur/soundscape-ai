"""Sinyal seviyesi istatistikleri ve kalite uyarıları (sorumlu: 1. kişi).

Sinyalin KENDİ örnekleme hızında çalıştırılır: hız dönüştürme tepe
değerlerini değiştirir ve kırpılmayı gizler.

Eşikler, sınıflarımıza ait 253 özgün TUT 2017 kaydına göre ayarlandı. Sessiz
ortamlar gerçekten sessiz: ortalama seviyenin (RMS) ortancası ofiste yaklaşık
-62 dBFS, ormanda -61 dBFS (şehir merkezinde -37). En sessiz kayıt -71,5 dBFS
ve hiçbir kaydın hiçbir 50 ms'lik parçası -80 dBFS'nin altına inmiyor. Bu
yüzden uyarılar yalnızca bu aralığın dışında çıkar; normal, sessiz bir ofis
kaydı kusurlu sayılmaz.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12
CLIP_LEVEL = 0.999  # mutlak değeri bu ya da üstünde olan örnek kırpılmış sayılır
SILENCE_DBFS = -80.0  # bundan sessiz 50 ms'lik parçalar sessiz sayılır
VERY_QUIET_DBFS = -75.0  # genel seviye, eğitimdeki en sessiz kayıttan da düşük
FRAME_SECONDS = 0.05


def _dbfs(x: float) -> float:
    return float(20 * np.log10(max(x, EPS)))


def signal_stats(y: np.ndarray, sr: int) -> dict[str, float]:
    """Tek kanallı sinyalin seviyesi, dinamiği ve kusurları (gereken yerde dBFS cinsinden)."""
    y = np.asarray(y, dtype=np.float64)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0

    frame = max(1, int(FRAME_SECONDS * sr))
    n_frames = len(y) // frame
    if n_frames:
        frame_rms = np.sqrt(np.mean(y[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
        silence_ratio = float(np.mean(20 * np.log10(np.maximum(frame_rms, EPS)) < SILENCE_DBFS))
    else:
        silence_ratio = 0.0

    return {
        "duration_seconds": round(len(y) / sr, 3),
        "sample_rate": int(sr),
        "peak_dbfs": round(_dbfs(peak), 2),
        "rms_dbfs": round(_dbfs(rms), 2),
        "crest_factor_db": round(_dbfs(peak) - _dbfs(rms), 2),
        "dc_offset": round(float(np.mean(y)) if y.size else 0.0, 5),
        "clipping_ratio": round(float(np.mean(np.abs(y) >= CLIP_LEVEL)) if y.size else 0.0, 5),
        "silence_ratio": round(silence_ratio, 3),
    }


def quality_flags(stats: dict[str, float]) -> list[dict[str, str]]:
    """``signal_stats`` sonucuna göre okunabilir uyarılar (Türkçe, uygulamada gösterilir)."""
    flags = []
    if stats["clipping_ratio"] > 0.001:
        flags.append({
            "code": "clipping",
            "message": f"Kırpılma var: örneklerin %{stats['clipping_ratio'] * 100:.2f}'i tam ölçekte. "
                       "Kayıt seviyesi fazla yüksek, tahmin etkilenebilir.",
        })
    if stats["silence_ratio"] > 0.5:
        flags.append({
            "code": "mostly_silent",
            "message": f"Kaydın %{stats['silence_ratio'] * 100:.0f}'i neredeyse sessiz.",
        })
    if stats["rms_dbfs"] < VERY_QUIET_DBFS:
        flags.append({
            "code": "very_quiet",
            "message": f"Kayıt seviyesi çok düşük (ortalama {stats['rms_dbfs']:.0f} dBFS); "
                       "eğitim verisindeki en sessiz kayıtlardan bile daha sessiz.",
        })
    if abs(stats["dc_offset"]) > 0.01:
        flags.append({
            "code": "dc_offset",
            "message": "Sinyalde DC kayması var (donanım veya dönüştürme kusuru olabilir).",
        })
    return flags
