"""Uygulama ile PDF raporun ortak kullandığı Türkçe metinler ve sayı biçimleri (sorumlu: 3. kişi).

Kullanıcının bir ``AnalysisResult`` hakkında okuduğu her şey burada bir kez
yazılır; böylece ekran ve PDF her zaman aynı şeyi söyler.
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
UNFAMILIAR_NOTICE = (
    "Bu ses, modelin eğitildiği kayıtların hiçbirine yeterince benzemiyor. Model yine de beş "
    "ortamdan birini seçmek zorunda olduğu için olasılıklar bu kayıtta güvenilir değildir. "
    "Efekt sesleri, düzenlenmiş veya çok yüksek sesli kayıtlar buna yol açabilir."
)
UNFAMILIAR_HINT = "Kayıt, beş ortamdan hiçbirine güvenle bağlanamadı"
FORENSIC_NOTICE = "Adli bulgular kesin kanıt değil, incelenmesi gereken ipuçlarıdır."

CLASS_ICONS = {
    "city_center": "🏙️",
    "forest_path": "🌲",
    "office": "🏢",
    "home": "🏠",
    "metro_station": "🚇",
}
# Her ortamın kendine ait rengi (sonuç kartı, olasılık çubuğu, PDF). Yazılar bu
# renklerle yazılmaz; renkler yalnızca simgelerin arkasında ve grafik işaretlerinde kullanılır.
SCENE_THEME = {
    "city_center": {"accent": "#257de0", "soft": "#e8f1fc"},
    "forest_path": {"accent": "#0a8a2a", "soft": "#e6f4ea"},
    "office": {"accent": "#6a4ce2", "soft": "#efebfc"},
    "home": {"accent": "#e0661f", "soft": "#fdf0e8"},
    "metro_station": {"accent": "#c2417a", "soft": "#fbeaf1"},
}
DEFAULT_THEME = {"accent": "#257de0", "soft": "#e8f1fc"}
UNFAMILIAR_THEME = {"accent": "#5b6b80", "soft": "#eef1f5"}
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


def prediction_notice(prediction: dict[str, Any]) -> str | None:
    """Tahminin altında gösterilecek güven uyarısı; gerek yoksa ``None``."""
    if prediction.get("unfamiliar"):
        return UNFAMILIAR_NOTICE
    return UNCERTAIN_NOTICE if prediction["uncertain"] else None


def confidence_badge(prediction: dict[str, Any]) -> tuple[str, str]:
    """Sonuç kartındaki güven etiketi: ``(yazı, "warn" | "ok")``."""
    if prediction.get("unfamiliar"):
        return "Tahmin güvenilir değil", "warn"
    return ("Belirsiz tahmin", "warn") if prediction["uncertain"] else ("Net tahmin", "ok")


def fmt_percent(p: float) -> str:
    return f"%{p * 100:.0f}"


def fmt_size(n_bytes: int | float) -> str:
    size = float(n_bytes)
    for unit in ("bayt", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "bayt" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("buraya hiç ulaşılmamalı")


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} sn"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} dk {rest:02d} sn"


def _channels(n: int) -> str:
    return {1: "1 (mono)", 2: "2 (stereo)"}.get(n, str(n))


# (anahtar, Türkçe etiket, biçimlendirici); sıra ekrandaki sıradır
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
    """``read_metadata`` sonucunu (Türkçe etiket, değer) satırlarına çevirir."""
    rows = [(label, fmt(meta[key])) for key, label, fmt in _META_FIELDS if meta.get(key) is not None]
    riff = meta.get("riff")
    if riff:
        chunks = ", ".join(c["id"].strip() for c in riff.get("chunks", []))
        rows.append(("WAV bölümleri (RIFF)", chunks or "-"))
        if riff.get("size_matches") is not None:
            rows.append(("Başlıktaki boyut doğru mu", "Evet" if riff["size_matches"] else "Hayır"))
    return rows


def tag_rows(meta: dict[str, Any]) -> list[tuple[str, str]]:
    """Dosyaya gömülü yazılar: ID3 / Vorbis etiketleri, RIFF INFO ve Yayın WAV (bext) alanları."""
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
    """Bir ``AnalysisResult`` içindeki adli bulgular ve kalite uyarıları; önce uyarılar gelir."""
    items = [dict(f) for f in result.forensic_findings]
    items += [{"code": f["code"], "severity": "warning", "message": f["message"]} for f in result.quality_flags]
    return sorted(items, key=lambda f: f["severity"] != "warning")


def window_label(i: int, duration: float, clip_seconds: float = CLIP_SECONDS) -> str:
    """``i`` numaralı analiz penceresinin '10-20 sn' biçiminde etiketi (bkz. ``split_into_clips``)."""
    start = i * clip_seconds
    end = min((i + 1) * clip_seconds, duration)
    return f"{start:.0f}-{end:.0f} sn"
