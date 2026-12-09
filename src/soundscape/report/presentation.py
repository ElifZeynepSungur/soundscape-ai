"""Turkish labels and number formats shared by the app and the PDF report (owner: Person 3).

Everything a user reads about an ``AnalysisResult`` is worded here once, so
the screen and the PDF always say the same thing.
"""

from __future__ import annotations

from typing import Any

from soundscape.config import CLASS_NAMES_TR, CLIP_SECONDS

DISCLAIMER = (
    "SoundScape AI, kaydın alındığı ortamın türünü tahmin eder. "
    "Kesin coğrafi konum veya adres tespiti yapmaz."
)
DEMO_NOTICE = (
    "DEMO MODU: eğitilmiş model (models/best_model.joblib) henüz yok. "
    "Tahmin skorları rastgeledir, gerçek bir sonuç değildir."
)
UNCERTAIN_NOTICE = (
    "Model bu kayıt için emin değil: en yüksek olasılık düşük ya da ilk iki ortam "
    "birbirine çok yakın. Sonucu dikkatli yorumlayın."
)
FORENSIC_NOTICE = "Adli bulgular kesin kanıt değil, incelenmesi gereken ipuçlarıdır."

CLASS_ICONS = {
    "city_center": "🏙️",
    "forest_path": "🌲",
    "office": "🏢",
    "home": "🏠",
    "metro_station": "🚇",
}
# Identity colour of each scene (result card, probability bar, PDF). Text never
# wears these colours; they sit behind icons and on marks only.
SCENE_THEME = {
    "city_center": {"accent": "#257de0", "soft": "#e8f1fc"},
    "forest_path": {"accent": "#0a8a2a", "soft": "#e6f4ea"},
    "office": {"accent": "#6a4ce2", "soft": "#efebfc"},
    "home": {"accent": "#e0661f", "soft": "#fdf0e8"},
    "metro_station": {"accent": "#c2417a", "soft": "#fbeaf1"},
}
DEFAULT_THEME = {"accent": "#257de0", "soft": "#e8f1fc"}
SCENE_HINTS_TR = {
    "city_center": "Trafik, kalabalık, korna ve adım sesleri",
    "forest_path": "Kuş sesleri, rüzgâr, yaprak hışırtısı",
    "office": "Klavye, havalandırma, alçak sesle konuşma",
    "home": "Ev aletleri, televizyon, sakin iç mekân",
    "metro_station": "Tren gürültüsü, anonslar, yankılı mekân",
}
BAND_NAMES_TR = {
    "low_0_250": "Düşük (0-250 Hz)",
    "mid_250_2000": "Orta (250 Hz-2 kHz)",
    "high_2000_6000": "Yüksek (2-6 kHz)",
    "air_6000_plus": "Çok yüksek (6 kHz üstü)",
}
SEVERITY_TR = {"warning": "Uyarı", "info": "Bilgi"}


def scene_name(label: str) -> str:
    return CLASS_NAMES_TR.get(label, label)


def scene_theme(label: str) -> dict[str, str]:
    return SCENE_THEME.get(label, DEFAULT_THEME)


def fmt_percent(p: float) -> str:
    return f"%{p * 100:.0f}"


def fmt_size(n_bytes: int | float) -> str:
    size = float(n_bytes)
    for unit in ("bayt", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "bayt" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} sn"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} dk {rest:02d} sn"


def _channels(n: int) -> str:
    return {1: "1 (mono)", 2: "2 (stereo)"}.get(n, str(n))


# label, formatter; order is the order on screen
_META_FIELDS: list[tuple[str, str, Any]] = [
    ("file_name", "Dosya adı", str),
    ("file_size_bytes", "Dosya boyutu", fmt_size),
    ("extension", "Uzantı", lambda v: f".{v}" if v else "-"),
    ("detected_container", "Gerçek biçim (dosya imzası)", lambda v: str(v).upper() if v else "tanınmadı"),
    ("container", "Biçim (çözücüye göre)", str),
    ("encoding", "Kodlama", str),
    ("sample_rate", "Örnekleme hızı", lambda v: f"{v} Hz"),
    ("channels", "Kanal", _channels),
    ("duration_seconds", "Süre", fmt_duration),
    ("frames", "Örnek sayısı", lambda v: f"{v:,}".replace(",", ".")),
    ("modified_utc", "Değiştirilme zamanı (UTC)", str),
    ("ctime_utc", "Oluşturma / değişiklik zamanı (UTC)", str),
    ("technical_error", "Okuma hatası", str),
    ("tags_error", "Etiket okuma hatası", str),
]


def metadata_rows(meta: dict[str, Any]) -> list[tuple[str, str]]:
    """``read_metadata`` output as (Turkish label, value) rows."""
    rows = [(label, fmt(meta[key])) for key, label, fmt in _META_FIELDS if meta.get(key) is not None]
    riff = meta.get("riff")
    if riff:
        chunks = ", ".join(c["id"].strip() for c in riff.get("chunks", []))
        rows.append(("WAV bölümleri (RIFF)", chunks or "-"))
        if riff.get("size_matches") is not None:
            rows.append(("Başlıktaki boyut doğru mu", "Evet" if riff["size_matches"] else "Hayır"))
    return rows


def tag_rows(meta: dict[str, Any]) -> list[tuple[str, str]]:
    """Embedded text: ID3 / Vorbis tags, RIFF INFO and Broadcast WAV fields."""
    riff = meta.get("riff") or {}
    rows = [(k, str(v)) for k, v in (meta.get("tags") or {}).items()]
    rows += [(f"RIFF INFO {k}", str(v)) for k, v in riff.get("info", {}).items()]
    rows += [(f"bext {k}", str(v)) for k, v in riff.get("bext", {}).items() if v]
    return rows


def signal_rows(stats: dict[str, float]) -> list[tuple[str, str]]:
    return [
        ("Tepe seviye", f"{stats['peak_dbfs']:.1f} dBFS"),
        ("Ortalama seviye (RMS)", f"{stats['rms_dbfs']:.1f} dBFS"),
        ("Tepe / ortalama farkı", f"{stats['crest_factor_db']:.1f} dB"),
        ("Kırpılan örnek oranı", f"%{stats['clipping_ratio'] * 100:.2f}"),
        ("Sessiz bölüm oranı", fmt_percent(stats["silence_ratio"])),
        ("DC kayması", f"{stats['dc_offset']:.4f}"),
        ("Örnekleme hızı (özgün)", f"{stats['sample_rate']} Hz"),
    ]


def band_rows(band_energy: dict[str, float]) -> list[tuple[str, str]]:
    return [(BAND_NAMES_TR.get(k, k), fmt_percent(v)) for k, v in band_energy.items()]


def dominant_rows(dominant: list[dict[str, float]]) -> list[tuple[str, str]]:
    return [(f"{i}.", f"{d['hz']:.0f} Hz ({d['db']:.0f} dB)") for i, d in enumerate(dominant, 1)]


def all_findings(result: Any) -> list[dict[str, str]]:
    """Forensic findings and quality flags of an ``AnalysisResult``, warnings first."""
    items = [dict(f) for f in result.forensic_findings]
    items += [{"code": f["code"], "severity": "warning", "message": f["message"]} for f in result.quality_flags]
    return sorted(items, key=lambda f: f["severity"] != "warning")


def window_label(i: int, duration: float, clip_seconds: float = CLIP_SECONDS) -> str:
    """'10-20 sn' style label of analysis window ``i`` (see ``split_into_clips``)."""
    start = i * clip_seconds
    end = min((i + 1) * clip_seconds, duration)
    return f"{start:.0f}-{end:.0f} sn"
