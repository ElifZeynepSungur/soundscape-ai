"""Signal-level statistics and quality flags (owner: Person 1).

Run on the signal at its NATIVE sample rate: resampling changes peaks and
hides clipping.

Thresholds are calibrated on 253 TUT 2017 originals of our classes. Quiet
scenes are genuinely quiet: median RMS is about -62 dBFS for office and
-61 dBFS for forest (city centre: -37), the quietest clip is -71.5 dBFS and
no 50 ms frame of any clip falls below -80 dBFS. Flags therefore fire only
outside that range, so a normal quiet office is not reported as a defect.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12
CLIP_LEVEL = 0.999  # |sample| at or above this counts as clipped
SILENCE_DBFS = -80.0  # 50 ms frames quieter than this count as silent
VERY_QUIET_DBFS = -75.0  # overall RMS below the quietest training clip
FRAME_SECONDS = 0.05


def _dbfs(x: float) -> float:
    return float(20 * np.log10(max(x, EPS)))


def signal_stats(y: np.ndarray, sr: int) -> dict[str, float]:
    """Level, dynamics and defects of a mono signal (values in dBFS where relevant)."""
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
    """Human-readable warnings (Turkish, shown in the app) for ``signal_stats``."""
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
