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
    UNFAMILIAR_HINT,
    UNFAMILIAR_THEME,
    confidence_badge,
    fmt_percent,
    scene_name,
    scene_theme,
)

_LOGO_BARS = [(12.5, 27, 10), (21, 19, 26), (29.5, 12, 40), (38, 21, 22), (46.5, 16, 32)]


def _one_line(markup: str) -> str:
    return re.sub(r">\s+<", "><", " ".join(line.strip() for line in markup.splitlines() if line.strip()))


def logo_svg(css_class: str = "ss-logo", gradient_id: str = "ss-logo-g") -> str:
    """Logo; aynı sayfada iki kez kullanılırsa her birine ayrı ``gradient_id`` verilir."""
    bars = "".join(f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2.5"/>' for x, y, h in _LOGO_BARS)
    return (
        f'<svg class="{css_class}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<defs><linearGradient id="{gradient_id}" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#4f9df0"/><stop offset="1" stop-color="#0e3d7e"/></linearGradient></defs>'
        f'<rect width="64" height="64" rx="16" fill="url(#{gradient_id})"/><g fill="#fff">{bars}</g></svg>'
    )


def _equalizer(n_bars: int = 34) -> str:
    """Başlık bandının sağındaki süs amaçlı, hareketli ses çubukları (veri göstermez).

    Çubuk boyları ortada yükselen bir zarf ile dalgalanır; her çubuğun hareketi
    farklı bir anda başlar, böylece hep birlikte inip kalkmazlar.
    """
    bars = []
    for i in range(n_bars):
        envelope = math.sin(math.pi * (i + 0.5) / n_bars) ** 0.8
        height = 18 + 82 * envelope * (0.55 + 0.45 * abs(math.sin(i * 1.7)))
        delay = -((i * 0.37) % 1.5)
        bars.append(f'<i style="--h:{height:.0f}%;--d:{delay:.2f}s"></i>')
    return f'<div class="ss-eq" aria-hidden="true">{"".join(bars)}</div>'


def header() -> str:
    pills = ["🎯 5 ortam türü", "🔐 SHA-256 bütünlük", "🕵️ Adli analiz", "📊 Etkileşimli grafikler", "📄 PDF rapor"]
    pill_html = "".join(f'<span class="ss-pill">{p}</span>' for p in pills)
    return _one_line(f"""
        <div class="ss-header">
          {logo_svg()}
          <div>
            <div class="ss-title">SoundScape <span>AI</span></div>
            <div class="ss-tagline">Ses kaydından ortam türü tahmini ve adli ses analizi</div>
            <div class="ss-pills">{pill_html}</div>
          </div>
          {_equalizer()}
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
            f'<div class="ss-card ss-scene" style="--accent:{theme["accent"]};--soft:{theme["soft"]}">'
            f'<div class="ss-emoji">'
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
    """Numaralı ve birbirine çizgiyle bağlı analiz adımları."""
    steps = "".join(
        f'<div class="ss-step"><div class="ss-n">{i}</div><div class="ss-step-card">'
        f'<div class="ss-step-icon">{icon}</div><b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div>'
        for i, (icon, title, text) in enumerate(PIPELINE, 1)
    )
    return f'<div class="ss-flow">{steps}</div>'


def _ring(confidence: float) -> str:
    """Güven halkası; sayfa açılınca dolarak çizilir (bkz. ``ss-ring`` animasyonu)."""
    r = 46
    circumference = 2 * math.pi * r
    filled = max(0.0, min(1.0, confidence)) * circumference
    return _one_line(f"""
        <div class="ss-ring">
          <svg viewBox="0 0 112 112" aria-hidden="true">
            <circle class="ss-ring-track" cx="56" cy="56" r="{r}" fill="none" stroke="#e3e8ef" stroke-width="10"/>
            <circle class="ss-ring-bar" cx="56" cy="56" r="{r}" fill="none" stroke="#ffffff" stroke-width="10"
              stroke-linecap="round" stroke-dasharray="{filled:.1f} {circumference:.1f}"/>
          </svg>
          <div class="ss-ring-text"><div class="ss-ring-value">{fmt_percent(confidence)}</div>
          <div class="ss-ring-label">güven</div></div>
        </div>
    """)


def _runner_up(prediction: dict[str, Any]) -> str:
    """İkinci en olası ortam; olasılıklar yoksa boş."""
    probabilities = prediction.get("probabilities") or {}
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) < 2:
        return ""
    label, p = ranked[1]
    return (
        f'<div class="ss-runner">İkinci sırada: {CLASS_ICONS.get(label, "")} '
        f'<b>{html.escape(scene_name(label))}</b> · {fmt_percent(p)}</div>'
    )


def result_hero(prediction: dict[str, Any], n_warnings: int) -> str:
    label = prediction["label"]
    if prediction.get("unfamiliar"):  # ortam adı ve yüzde gösterilmez: ikisi de yanıltıcı olur
        theme, icon, eyebrow, name = UNFAMILIAR_THEME, "❔", "Ortam belirlenemedi", "Tanınmayan ses"
        detail = f'<div class="ss-runner">{html.escape(UNFAMILIAR_HINT)}</div>'
        ring = ""
    else:
        theme, icon = scene_theme(label), CLASS_ICONS.get(label, "🎧")
        eyebrow, name = "Tahmin edilen ortam", scene_name(label)
        detail, ring = _runner_up(prediction), _ring(prediction["confidence"])
    badges = []
    if prediction["is_demo"]:
        badges.append('<span class="ss-badge warn">⚠️ Demo modu</span>')
    text, kind = confidence_badge(prediction)
    badges.append(f'<span class="ss-badge {kind}">{"❓" if kind == "warn" else "✓"} {text}</span>')
    if n_warnings:
        badges.append(f'<span class="ss-badge warn">🕵️ {n_warnings} adli uyarı</span>')
    else:
        badges.append('<span class="ss-badge ok">🕵️ Adli uyarı yok</span>')
    return _one_line(f"""
        <div class="ss-hero" style="--accent:{theme['accent']};--soft:{theme['soft']}">
          <div class="ss-mark" aria-hidden="true">{icon}</div>
          <div class="ss-icon">{icon}</div>
          <div class="ss-hero-text">
            <div class="ss-eyebrow" lang="tr">{eyebrow}</div>
            <div class="ss-scene-name">{html.escape(name)}</div>
            {detail}
            <div class="ss-badges">{''.join(badges)}</div>
          </div>
          {ring}
        </div>
    """)


def _kpi_value(value: Any) -> str:
    """"10.0 sn" gibi bir değerde birimi küçük yazar; dar kutuya sığmasını kolaylaştırır."""
    text = str(value)
    m = re.fullmatch(r"([-+]?[\d.,]+) ([^\d\s]+)", text)
    if m is None:
        return html.escape(text)
    return f'{html.escape(m[1])}<span class="ss-kpi-unit"> {html.escape(m[2])}</span>'


def kpis(items: list[tuple[str, ...]]) -> str:
    """Özet kutuları: ``(etiket, değer)`` ya da simgeli ``(etiket, değer, simge)``."""
    cells = []
    for label, value, *icon in items:
        icon_html = f'<div class="ss-kpi-icon">{icon[0]}</div>' if icon else ""
        cells.append(
            f'<div class="ss-kpi">{icon_html}<div class="ss-kpi-label">{html.escape(label)}</div>'
            f'<div class="ss-kpi-value">{_kpi_value(value)}</div></div>'
        )
    # Sütun sayısını sayfanın değil kutuların bulunduğu alanın genişliği belirler (bkz. style.py)
    return f'<div class="ss-kpis-wrap"><div class="ss-kpis">{"".join(cells)}</div></div>'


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


def model_scores(metrics: dict[str, Any]) -> str:
    """Kenar çubuğu: modelin test verisinde her ortamı doğru bilme oranı (duyarlılık)."""
    test = metrics.get("test") or {}
    rows = []
    for label in metrics.get("labels") or []:
        recall = (test.get(label) or {}).get("recall")
        if not isinstance(recall, (int, float)):
            continue
        rows.append(
            f'<div class="ss-score"><span>{CLASS_ICONS.get(label, "")} '
            f'{html.escape(scene_name(label).split(" / ")[0])}</span>'
            f'<div class="ss-score-bar"><i style="width:{recall * 100:.0f}%"></i></div>'
            f"<b>{fmt_percent(recall)}</b></div>"
        )
    if not rows:
        return ""
    n_test = (metrics.get("split") or {}).get("test")
    head = (f"Hiç görmediği <b>{n_test}</b> test kaydında her ortamı doğru bilme oranı"
            if n_test else "Her ortamı doğru bilme oranı")
    return f'<div class="ss-scores"><div class="ss-scores-head">{head}</div>{"".join(rows)}</div>'


def footer(engine_version: str) -> str:
    return (
        f'<div class="ss-footer">{logo_svg("ss-mini-logo", "ss-logo-footer")}<b>SoundScape AI</b>'
        f"<span>· analiz motoru {html.escape(engine_version)} · "
        "ortam türünü tahmin eder, konum tespiti yapmaz</span></div>"
    )


def report_card(icon: str, title: str, text: str, items: list[str]) -> str:
    chips = "".join(f'<span class="ss-chip">{html.escape(i)}</span>' for i in items)
    return (
        f'<div class="ss-report"><div class="ss-report-icon">{icon}</div>'
        f'<div class="ss-report-title">{html.escape(title)}</div>'
        f'<div class="ss-report-text">{html.escape(text)}</div><div class="ss-chips">{chips}</div></div>'
    )
