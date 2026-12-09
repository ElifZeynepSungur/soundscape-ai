"""Streamlit uygulamasının HTML yapı taşları (sorumlu: 3. kişi).

Her fonksiyon ``st.markdown(..., unsafe_allow_html=True)`` için tek satırlık
HTML döndürür; sınıfların görünümü ``soundscape.ui.style`` içinde tanımlıdır.
Dosyadan gelen her yazı (dosya adı, etiketler) kaçışlanır (escape), böylece
bir dosya sayfaya kod sokamaz. Çıktı tek satırda tutulur, çünkü Markdown
girintili HTML'i kod bloğu sanar.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any

from soundscape.config import CLASSES
from soundscape.report.presentation import (
    CLASS_ICONS,
    SCENE_HINTS_TR,
    fmt_percent,
    scene_name,
    scene_theme,
)

_LOGO_BARS = [(12.5, 27, 10), (21, 19, 26), (29.5, 12, 40), (38, 21, 22), (46.5, 16, 32)]


def _one_line(markup: str) -> str:
    return re.sub(r">\s+<", "><", " ".join(line.strip() for line in markup.splitlines() if line.strip()))


def logo_svg(css_class: str = "ss-logo") -> str:
    bars = "".join(f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2.5"/>' for x, y, h in _LOGO_BARS)
    return (
        f'<svg class="{css_class}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<defs><linearGradient id="ss-logo-g" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#4f9df0"/><stop offset="1" stop-color="#0e3d7e"/></linearGradient></defs>'
        f'<rect width="64" height="64" rx="16" fill="url(#ss-logo-g)"/><g fill="#fff">{bars}</g></svg>'
    )


def _wave_svg() -> str:
    """Başlık yazısının arkasındaki süs amaçlı ses dalgası."""
    points = " ".join(
        f"{x},{50 + 38 * math.sin(x / 11) * math.exp(-((x - 180) / 120) ** 2):.1f}" for x in range(0, 361, 4)
    )
    return (
        '<svg class="ss-wave" viewBox="0 0 360 100" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<polyline points="{points}" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round"/></svg>'
    )


def header() -> str:
    pills = ["🎯 5 ortam türü", "🔐 SHA-256 bütünlük", "🕵️ Adli analiz", "📊 Etkileşimli grafikler", "📄 PDF rapor"]
    pill_html = "".join(f'<span class="ss-pill">{p}</span>' for p in pills)
    return _one_line(f"""
        <div class="ss-header">
          {logo_svg()}
          <div>
            <div class="ss-title">SoundScape AI</div>
            <div class="ss-tagline">Ses kaydından ortam türü tahmini ve adli ses analizi</div>
            <div class="ss-pills">{pill_html}</div>
          </div>
          {_wave_svg()}
        </div>
    """)


def disclaimer(text: str) -> str:
    return f'<div class="ss-disclaimer">ℹ️ {html.escape(text)}</div>'


def section(icon: str, title: str, subtitle: str = "") -> str:
    sub = f'<div class="ss-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    return _one_line(f"""
        <div class="ss-section"><div class="ss-section-icon">{icon}</div>
        <div><div class="ss-section-title">{html.escape(title)}</div>{sub}</div></div>
    """)


def scene_cards() -> str:
    cards = []
    for label in CLASSES:
        theme = scene_theme(label)
        cards.append(
            f'<div class="ss-card ss-scene" style="--accent:{theme["accent"]}">'
            f'<div class="ss-emoji" style="background:{theme["soft"]}">'
            f'{CLASS_ICONS.get(label, "")}</div><div><b>{html.escape(scene_name(label))}</b>'
            f'<span>{html.escape(SCENE_HINTS_TR.get(label, ""))}</span></div></div>'
        )
    return f'<div class="ss-grid">{"".join(cards)}</div>'


PIPELINE = [
    ("🔐", "SHA-256", "Dosyanın parmak izi, işlemden önce"),
    ("🧾", "Metadata", "Biçim, etiketler, WAV başlığı"),
    ("🎚️", "Ön işleme", "Tek kanal, 22 050 Hz, 10 sn pencereler"),
    ("🎼", "Özellikler", "MFCC ve spektral ölçümler"),
    ("🤖", "Model", "Her ortam için olasılık"),
    ("📄", "Rapor", "Grafikler ve PDF"),
]


def pipeline() -> str:
    parts = []
    for i, (icon, title, text) in enumerate(PIPELINE, 1):
        if i > 1:
            parts.append('<div class="ss-arrow">›</div>')
        parts.append(
            f'<div class="ss-step"><div class="ss-n">ADIM {i}</div><b>{icon} {html.escape(title)}</b>'
            f'<span>{html.escape(text)}</span></div>'
        )
    return f'<div class="ss-flow">{"".join(parts)}</div>'


def _ring(confidence: float, color: str) -> str:
    r = 46
    circumference = 2 * math.pi * r
    filled = max(0.0, min(1.0, confidence)) * circumference
    return _one_line(f"""
        <div class="ss-ring">
          <svg viewBox="0 0 112 112" aria-hidden="true">
            <circle cx="56" cy="56" r="{r}" fill="none" stroke="#e3e8ef" stroke-width="11"/>
            <circle cx="56" cy="56" r="{r}" fill="none" stroke="{color}" stroke-width="11" stroke-linecap="round"
              stroke-dasharray="{filled:.1f} {circumference:.1f}"/>
          </svg>
          <div class="ss-ring-text"><div class="ss-ring-value">{fmt_percent(confidence)}</div>
          <div class="ss-ring-label">güven</div></div>
        </div>
    """)


def result_hero(prediction: dict[str, Any], n_warnings: int) -> str:
    label = prediction["label"]
    theme = scene_theme(label)
    badges = []
    if prediction["is_demo"]:
        badges.append('<span class="ss-badge warn">⚠️ Demo modu</span>')
    if prediction["uncertain"]:
        badges.append('<span class="ss-badge warn">❓ Belirsiz tahmin</span>')
    else:
        badges.append('<span class="ss-badge ok">✓ Net tahmin</span>')
    if n_warnings:
        badges.append(f'<span class="ss-badge warn">🕵️ {n_warnings} adli uyarı</span>')
    else:
        badges.append('<span class="ss-badge ok">🕵️ Adli uyarı yok</span>')
    return _one_line(f"""
        <div class="ss-hero" style="--accent:{theme['accent']};--soft:{theme['soft']}">
          <div class="ss-icon">{CLASS_ICONS.get(label, '🎧')}</div>
          <div class="ss-hero-text">
            <div class="ss-eyebrow" lang="tr">Tahmin edilen ortam</div>
            <div class="ss-scene-name">{html.escape(scene_name(label))}</div>
            <div class="ss-badges">{''.join(badges)}</div>
          </div>
          {_ring(prediction['confidence'], theme['accent'])}
        </div>
    """)


def kpis(items: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<div class="ss-kpi"><div class="ss-kpi-label">{html.escape(k)}</div>'
        f'<div class="ss-kpi-value">{html.escape(str(v))}</div></div>'
        for k, v in items
    )
    return f'<div class="ss-kpis">{cells}</div>'


_FINDING_ICON = {"warning": "⚠️", "info": "ℹ️", "ok": "✅"}
_FINDING_CLASS = {"warning": "warn", "info": "info", "ok": "ok"}


def finding(severity: str, message: str) -> str:
    return (
        f'<div class="ss-finding {_FINDING_CLASS.get(severity, "info")}">'
        f'<div class="ss-finding-icon">{_FINDING_ICON.get(severity, "ℹ️")}</div>'
        f'<div class="ss-finding-text">{html.escape(message)}</div></div>'
    )


def hash_card(sha256: str) -> str:
    grouped = " ".join(sha256[i : i + 8] for i in range(0, len(sha256), 8))
    return (
        '<div class="ss-hash"><div class="ss-eyebrow" lang="tr">🔐 SHA-256 parmak izi</div>'
        f'<code>{html.escape(grouped)}</code></div>'
    )


def model_status(info: dict[str, Any]) -> str:
    if info.get("version") == "broken":
        color, title, text = "#dc3c3d", "Model yüklenemedi", "Ayrıntı aşağıda"
    elif info["is_demo"]:
        color, title, text = "#fbb315", "Demo modu", "Eğitilmiş model yok; skorlar rastgele"
    else:
        name = info.get("model_name") or "Eğitilmiş model"
        acc = info.get("accuracy")
        color, title = "#0aac23", str(name)
        text = f"Doğruluk {fmt_percent(acc)}" if isinstance(acc, (int, float)) else "Yüklendi ve kullanılıyor"
    return (
        f'<div class="ss-model"><div class="ss-dot" style="background:{color}"></div>'
        f'<div><b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div>'
    )


def footer(engine_version: str) -> str:
    return (
        f'<div class="ss-footer">SoundScape AI · analiz motoru {html.escape(engine_version)} · '
        "ortam türünü tahmin eder, konum tespiti yapmaz</div>"
    )


def report_card(icon: str, title: str, text: str, items: list[str]) -> str:
    chips = "".join(f'<span class="ss-chip">{html.escape(i)}</span>' for i in items)
    return (
        f'<div class="ss-report"><div class="ss-report-icon">{icon}</div>'
        f'<div class="ss-report-title">{html.escape(title)}</div>'
        f'<div class="ss-report-text">{html.escape(text)}</div><div class="ss-chips">{chips}</div></div>'
    )
