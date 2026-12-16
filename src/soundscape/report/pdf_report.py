"""PDF analiz raporu (sorumlu: 3. kişi).

``build_pdf_report(result)`` bir ``AnalysisResult`` nesnesini
``st.download_button`` için PDF baytlarına çevirir. İçerik sırasıyla:

1. kapak bandı, sonuç kartı (ortam, güven halkası, durum etiketleri, tipik
   sesler) ve temel bilgiler;
2. ortam tahmini: uyarılar, olasılık grafiği, pencere tablosu;
3. dosya bütünlüğü: SHA-256 ve teknik metadata;
4. adli bulgular, kayıt kalitesi, seviye ve frekans özeti;
5. dalga formu, log-Mel spektrogram ve MFCC grafikleri;
6. dosyada varsa gömülü etiketler.

Görünüm uygulamayla aynıdır: aynı mavi, sonuç kartında ortamın kendi rengi
ve uyarılar için yumuşak renkli kutular. Türkçe harfler (ş, ğ, ı, İ) için
Unicode bir yazı tipi gerekir: matplotlib ile birlikte gelen (zaten bağımlılık
olan) DejaVu Sans PDF'e gömülür. PDF'in kendi yazı tipleri bu harfleri basamaz.
"""

from __future__ import annotations

import io
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
from fpdf import FPDF, FontFace
from fpdf.enums import XPos, YPos
from fpdf.pattern import LinearGradient

from soundscape.report import plots
from soundscape.report.presentation import (
    DEMO_NOTICE,
    DISCLAIMER,
    FORENSIC_NOTICE,
    SCENE_HINTS_TR,
    SEVERITY_TR,
    UNFAMILIAR_HINT,
    UNFAMILIAR_THEME,
    all_findings,
    band_rows,
    confidence_badge,
    dominant_rows,
    fmt_duration,
    fmt_percent,
    fmt_size,
    metadata_rows,
    prediction_notice,
    scene_name,
    scene_theme,
    signal_rows,
    tag_rows,
    window_label,
)

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
MAX_WINDOW_ROWS = 30  # daha uzun kayıtlarda tablo ilk 30 pencereyi gösterir

Color = tuple[int, int, int]
INK: Color = (25, 25, 25)
INK_2: Color = (95, 102, 115)
WHITE: Color = (255, 255, 255)
BLUE: Color = (37, 125, 224)
BLUE_DARK: Color = (23, 87, 172)
NAVY: Color = (14, 61, 126)
LINE: Color = (227, 232, 239)
SOFT: Color = (243, 246, 250)
ZEBRA: Color = (248, 250, 252)
HEADING_FILL: Color = (234, 241, 251)
CALLOUT = {  # önem derecesi -> (şerit, zemin, yazı rengi)
    "warning": ((245, 159, 0), (255, 248, 236), (140, 74, 0)),
    "info": (BLUE, (240, 246, 254), BLUE_DARK),
    "ok": ((10, 172, 35), (240, 249, 242), (10, 110, 30)),
}
BADGE = {  # tür -> (zemin, yazı rengi)
    "warn": ((255, 240, 219), (160, 84, 0)),
    "ok": ((228, 244, 232), (10, 110, 30)),
}
LOGO_BARS = [(12.5, 27, 10), (21, 19, 26), (29.5, 12, 40), (38, 21, 22), (46.5, 16, 32)]  # 64 birimlik ızgarada (x, y, yükseklik)


def _rgb(hex_color: str) -> Color:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


class _Report(FPDF):
    def __init__(self, file_name: str, engine_version: str) -> None:
        super().__init__(format="A4")
        self.file_name = file_name
        self.engine_version = engine_version
        self.set_margins(15, 15, 15)
        self.set_auto_page_break(True, margin=20)
        self.add_font("DejaVu", "", FONT_DIR / "DejaVuSans.ttf")
        self.add_font("DejaVu", "B", FONT_DIR / "DejaVuSans-Bold.ttf")
        self.add_font("DejaVuMono", "", FONT_DIR / "DejaVuSansMono.ttf")
        self.set_font("DejaVu", size=10)
        self.set_text_color(*INK)
        self.section_no = 0

    @property
    def content_width(self) -> float:
        return self.w - self.l_margin - self.r_margin

    # --- her sayfada tekrarlanan öğeler ----------------------------------------------
    def header(self) -> None:
        if self.page_no() == 1:
            return  # ilk sayfadaki kapak bandını build_pdf_report çizer
        self.logo(self.l_margin, 8, 6)
        self.set_xy(self.l_margin + 8, 8)
        self.set_font("DejaVu", "B", 9)
        self.set_text_color(*NAVY)
        self.cell(60, 6, "SoundScape AI")
        self.set_font("DejaVu", size=8)
        self.set_text_color(*INK_2)
        self.set_xy(self.l_margin, 8)
        self.cell(0, 6, f"Ses analiz raporu  ·  {self.file_name}", align="R")
        self.set_draw_color(*LINE)
        self.set_line_width(0.3)
        self.line(self.l_margin, 16, self.w - self.r_margin, 16)
        self.set_y(21)
        self.set_text_color(*INK)

    def footer(self) -> None:
        self.set_draw_color(*LINE)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.h - 14, self.w - self.r_margin, self.h - 14)
        self.set_y(-12.5)
        self.set_font("DejaVu", size=7)
        self.set_text_color(*INK_2)
        self.cell(0, 5, f"SoundScape AI {self.engine_version}  ·  ortam türünü tahmin eder, konum tespiti yapmaz")
        self.set_x(self.l_margin)
        self.cell(0, 5, f"Sayfa {self.page_no()} / {{nb}}", align="R")
        self.set_text_color(*INK)

    def logo(self, x: float, y: float, size: float, inverse: bool = False) -> None:
        """Uygulamanın logosu: içinde beş ses çubuğu olan yuvarlak köşeli kare."""
        k = size / 64
        self.set_fill_color(*(WHITE if inverse else BLUE))
        self.rect(x, y, size, size, style="F", round_corners=True, corner_radius=16 * k)
        self.set_fill_color(*(BLUE if inverse else WHITE))
        for bx, by, bh in LOGO_BARS:
            self.rect(x + bx * k, y + by * k, 5 * k, bh * k, style="F", round_corners=True, corner_radius=2.4 * k)

    # --- yapı taşları ----------------------------------------------------------------
    def heading(self, text: str) -> None:
        if self.will_page_break(45):
            self.add_page()
        self.section_no += 1
        self.ln(4)
        y = self.get_y()
        self.set_fill_color(*BLUE)
        self.ellipse(self.l_margin, y, 8, 8, style="F")
        self.set_font("DejaVu", "B", 10)
        self.set_text_color(*WHITE)
        self.set_xy(self.l_margin, y)
        self.cell(8, 8, str(self.section_no), align="C")
        self.set_font("DejaVu", "B", 13)
        self.set_text_color(*INK)
        self.set_xy(self.l_margin + 11, y)
        self.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*LINE)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y() + 1.5, self.w - self.r_margin, self.get_y() + 1.5)
        self.ln(4.5)
        self.set_font("DejaVu", size=10)

    def paragraph(self, text: str, size: float = 10, color: Color = INK) -> None:
        self.set_font("DejaVu", size=size)
        self.set_text_color(*color)
        self.multi_cell(0, size * 0.5, text, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*INK)
        self.set_font("DejaVu", size=10)

    def callout(self, text: str, severity: str = "info", label: str | None = None) -> None:
        """Solunda renkli şerit olan yumuşak renkli kutu; uygulamadaki uyarılara benzer."""
        stripe, fill, ink = CALLOUT.get(severity, CALLOUT["info"])
        body = f"**{label}:** {text}" if label else text
        width = self.content_width - 6
        self.set_font("DejaVu", size=9)
        height = self.multi_cell(width, 4.8, body, markdown=True, padding=(2.6, 3, 2.6, 3), align="L",
                                 dry_run=True, output="HEIGHT")
        if self.will_page_break(height + 2):
            self.add_page()
        x, y = self.l_margin, self.get_y()
        self.set_fill_color(*fill)
        self.rect(x, y, self.content_width, height, style="F", round_corners=True, corner_radius=2)
        self.set_fill_color(*stripe)
        self.rect(x, y, 1.6, height, style="F")
        self.set_text_color(*ink)
        self.set_xy(x + 4, y)
        self.multi_cell(width, 4.8, body, markdown=True, padding=(2.6, 3, 2.6, 3), align="L",
                        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*INK)
        self.set_font("DejaVu", size=10)
        self.ln(2)

    def rows(self, rows: list[tuple[str, str]], headings: tuple[str, str] | None = None,
             widths: tuple[float, float] = (70, 110), width: float | None = None, align: str = "LEFT") -> None:
        if not rows:
            return
        if len(rows) <= 15 and self.will_page_break(7.2 * (len(rows) + 1)):
            self.add_page()  # kısa bir tablo iki sayfaya bölünmesin
        self.set_font("DejaVu", size=9)
        self.set_draw_color(*LINE)
        self.set_fill_color(*WHITE)  # zebra çizgilerinin arasındaki satırlar beyaz
        self.set_line_width(0.2)
        with self.table(
            col_widths=widths,
            width=width,
            align=align,
            first_row_as_headings=headings is not None,
            headings_style=FontFace(emphasis="BOLD", color=NAVY, fill_color=HEADING_FILL),
            borders_layout="HORIZONTAL_LINES",
            cell_fill_color=ZEBRA,
            cell_fill_mode="ROWS",
            line_height=6,
            padding=(0.6, 2),
            text_align="LEFT",
        ) as table:
            for row in ([headings] if headings else []) + rows:
                cells = table.row()
                for value in row:
                    cells.cell(str(value))
        self.set_font("DejaVu", size=10)
        self.ln(3)

    def rows_side_by_side(self, left: tuple[tuple[str, str], list[tuple[str, str]]],
                          right: tuple[tuple[str, str], list[tuple[str, str]]]) -> None:
        """İki kısa tablo yan yana; her biri (başlıklar, satırlar) olarak verilir."""
        width = (self.content_width - 6) / 2
        if self.will_page_break(7.2 * (max(len(left[1]), len(right[1])) + 1)):
            self.add_page()
        top = self.get_y()
        self.rows(left[1], left[0], widths=(55, 45), width=width, align="LEFT")
        bottom = self.get_y()
        self.set_y(top)
        self.rows(right[1], right[0], widths=(30, 70), width=width, align="RIGHT")
        self.set_y(max(bottom, self.get_y()))

    def png(self, data: bytes, caption: str) -> None:
        if self.will_page_break(70):
            self.add_page()
        self.image(io.BytesIO(data), w=self.content_width)
        self.paragraph(caption, size=8, color=INK_2)
        self.ln(3)

    def badge(self, x: float, y: float, text: str, kind: str) -> float:
        """Yuvarlak köşeli etiket; genişliğini döndürür."""
        fill, ink = BADGE[kind]
        self.set_font("DejaVu", "B", 7.5)
        w = self.get_string_width(text) + 6
        self.set_fill_color(*fill)
        self.rect(x, y, w, 5.6, style="F", round_corners=True, corner_radius=2.8)
        self.set_text_color(*ink)
        self.set_xy(x, y)
        self.cell(w, 5.6, text, align="C")
        self.set_text_color(*INK)
        return w

    def ring(self, cx: float, cy: float, r: float, value: float, color: Color) -> None:
        """Güven halkası: gri bir iz ve saat 12'den başlayan, ``value`` (0-1) kadar dolu bir yay."""
        self.set_line_width(3.2)
        self.set_draw_color(*LINE)
        self.ellipse(cx - r, cy - r, 2 * r, 2 * r, style="D")
        value = max(0.0, min(1.0, value))
        if value > 0:
            self.set_draw_color(*color)
            # fpdf2 açıları: saat 3 yönünden başlar, sayfada saat yönünde artar (y aşağı doğru).
            self.arc(cx - r, cy - r, 2 * r, -90, -90 + 360 * value, style="D")
        self.set_line_width(0.2)
        self.set_font("DejaVu", "B", 15)
        self.set_text_color(*INK)
        self.set_xy(cx - r, cy - 5)
        self.cell(2 * r, 7, fmt_percent(value), align="C")
        self.set_font("DejaVu", size=7)
        self.set_text_color(*INK_2)
        self.set_xy(cx - r, cy + 2)
        self.cell(2 * r, 4, "güven", align="C")
        self.set_text_color(*INK)

    def kpis(self, items: list[tuple[str, str]]) -> None:
        gap = 3
        w = (self.content_width - gap * (len(items) - 1)) / len(items)
        y = self.get_y()
        for i, (label, value) in enumerate(items):
            x = self.l_margin + i * (w + gap)
            self.set_draw_color(*LINE)
            self.set_line_width(0.3)
            self.set_fill_color(*WHITE)
            self.rect(x, y, w, 16, style="DF", round_corners=True, corner_radius=2.5)
            self.set_xy(x + 3.5, y + 2.6)
            self.set_font("DejaVu", size=7.5)
            self.set_text_color(*INK_2)
            self.cell(w - 7, 4, label)
            self.set_xy(x + 3.5, y + 7.6)
            self.set_font("DejaVu", "B", 11)
            self.set_text_color(*INK)
            self.cell(w - 7, 6, value)
        self.set_xy(self.l_margin, y + 16 + 4)
        self.set_font("DejaVu", size=10)


def _cover(pdf: _Report, generated_at: datetime) -> None:
    band_h = 44
    with pdf.use_pattern(LinearGradient(0, 0, pdf.w, band_h, [NAVY, BLUE_DARK, (51, 140, 237)])):
        pdf.rect(0, 0, pdf.w, band_h, style="F")
    # Bandın sağındaki süs amaçlı ses dalgası.
    pdf.set_draw_color(120, 175, 240)
    pdf.set_line_width(0.6)
    points = [(130 + t, 31 + 9 * math.sin(t / 3.2) * math.exp(-((t - 40) / 26) ** 2)) for t in range(0, 81)]
    pdf.polyline(points)
    pdf.logo(pdf.l_margin, 11, 20, inverse=True)
    pdf.set_text_color(*WHITE)
    pdf.set_xy(pdf.l_margin + 25, 11)
    pdf.set_font("DejaVu", "B", 22)
    pdf.cell(0, 10, "SoundScape AI")
    pdf.set_xy(pdf.l_margin + 25, 21.5)
    pdf.set_font("DejaVu", size=11)
    pdf.cell(0, 6, "Ses analiz raporu: ortam türü tahmini ve adli inceleme")
    offset = generated_at.strftime("%z")  # "+0300"; saat dilimi yoksa ""
    zone = f" (UTC{offset[:3]}:{offset[3:]})" if offset else ""
    pdf.set_font("DejaVu", size=8)
    pdf.set_text_color(214, 230, 250)
    pdf.set_xy(pdf.l_margin, 8)
    pdf.cell(0, 5, f"Rapor tarihi: {generated_at:%d.%m.%Y %H:%M}{zone}", align="R")
    pdf.set_text_color(*INK)
    pdf.set_y(band_h + 6)


def _result_card(pdf: _Report, pred: dict[str, Any], n_warnings: int) -> None:
    unfamiliar = pred.get("unfamiliar", False)  # ortam adı ve yüzde yazılmaz: ikisi de yanıltıcı olur
    theme = UNFAMILIAR_THEME if unfamiliar else scene_theme(pred["label"])
    accent, soft = _rgb(theme["accent"]), _rgb(theme["soft"])
    x, y, w, h = pdf.l_margin, pdf.get_y(), pdf.content_width, 40
    with pdf.use_pattern(LinearGradient(x, y, x + w, y, [soft, WHITE])):
        pdf.rect(x, y, w, h, style="F", round_corners=True, corner_radius=4)
    pdf.set_draw_color(*LINE)
    pdf.set_line_width(0.3)
    pdf.rect(x, y, w, h, style="D", round_corners=True, corner_radius=4)
    pdf.set_fill_color(*accent)
    pdf.rect(x, y + 6, 2, h - 12, style="F", round_corners=True, corner_radius=1)

    pdf.set_xy(x + 8, y + 6)
    pdf.set_font("DejaVu", "B", 7.5)
    pdf.set_text_color(*INK_2)
    pdf.set_char_spacing(0.8)
    pdf.cell(0, 4, "ORTAM BELİRLENEMEDİ" if unfamiliar else "TAHMİN EDİLEN ORTAM")
    pdf.set_char_spacing(0)
    pdf.set_xy(x + 8, y + 10.5)
    pdf.set_font("DejaVu", "B", 21)
    pdf.set_text_color(*INK)
    pdf.cell(0, 10, "Tanınmayan ses" if unfamiliar else scene_name(pred["label"]))
    hint = SCENE_HINTS_TR.get(pred["label"])
    if unfamiliar:
        line = UNFAMILIAR_HINT
    else:
        line = f"Tipik sesler: {hint.lower()}" if hint else ""
    if line:
        pdf.set_xy(x + 8, y + 21)
        pdf.set_font("DejaVu", size=8.5)
        pdf.set_text_color(*INK_2)
        pdf.cell(0, 5, line)

    bx, by = x + 8, y + 28.5
    badges = []
    if pred["is_demo"]:
        badges.append(("Demo modu", "warn"))
    badges.append(confidence_badge(pred))
    badges.append((f"{n_warnings} adli uyarı", "warn") if n_warnings else ("Adli uyarı yok", "ok"))
    for text, kind in badges:
        bx += pdf.badge(bx, by, text, kind) + 2

    if not unfamiliar:
        pdf.ring(x + w - 22, y + h / 2, 13, pred["confidence"], accent)
    pdf.set_text_color(*INK)
    pdf.set_xy(pdf.l_margin, y + h + 4)


def build_pdf_report(result: Any, generated_at: datetime | None = None) -> bytes:
    """Bir ``AnalysisResult`` için PDF (bkz. modül açıklaması)."""
    generated_at = generated_at or datetime.now().astimezone()
    pred = result.prediction
    meta = result.metadata
    duration = len(result.y) / result.sr if len(result.y) else result.signal.get("duration_seconds", 0.0)
    findings = all_findings(result)
    n_warnings = sum(f["severity"] == "warning" for f in findings)

    pdf = _Report(result.file_name, result.engine_version)
    pdf.set_title(f"SoundScape AI analiz raporu: {result.file_name}")
    pdf.set_author("SoundScape AI")
    pdf.set_creator("SoundScape AI")
    pdf.add_page()
    _cover(pdf, generated_at)

    # --- Özet ----------------------------------------------------------------------
    pdf.set_font("DejaVu", size=9)
    pdf.set_text_color(*INK_2)
    pdf.cell(0, 5, f"Dosya: {result.file_name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*INK)
    pdf.ln(2)
    if pred is not None:
        _result_card(pdf, pred, n_warnings)
    rate = meta.get("sample_rate")
    pdf.kpis([
        ("Kayıt süresi", fmt_duration(duration)),
        ("İncelenen pencere", str(pred["n_clips"]) if pred else "-"),
        ("Biçim", str(meta.get("detected_container") or meta.get("extension") or "-").upper()),
        ("Örnekleme hızı", f"{rate / 1000:g} kHz" if rate else "-"),
        ("Dosya boyutu", fmt_size(meta.get("file_size_bytes", 0))),
    ])
    pdf.callout(DISCLAIMER, "info")

    # --- 1. Ortam tahmini ----------------------------------------------------------
    pdf.heading("Ortam tahmini")
    if pred is None:
        pdf.paragraph("Bu analizde ortam tahmini yapılmadı.")
    else:
        if pred["is_demo"]:
            pdf.callout(DEMO_NOTICE, "warning")
        if notice := prediction_notice(pred):
            pdf.callout(notice, "warning")
        pdf.png(plots.probability_png(pred["probabilities"]),
                f"Her ortamın olasılığı; tahmin edilen ortam kendi rengiyle gösterilir. "
                f"Sonuç {pred['n_clips']} adet 10 saniyelik pencerenin ortalamasıdır.")
        n = pred["n_clips"]
        if n > 1:
            classes = list(pred["probabilities"])
            rows = []
            for i, probs in enumerate(pred["clip_probabilities"][:MAX_WINDOW_ROWS]):
                best = max(range(len(classes)), key=lambda k: probs[k])
                rows.append((window_label(i, duration), f"{scene_name(classes[best])} ({fmt_percent(probs[best])})"))
            pdf.rows(rows, headings=("Pencere", "En olası ortam"))
            if n > MAX_WINDOW_ROWS:
                pdf.paragraph(f"İlk {MAX_WINDOW_ROWS} pencere gösteriliyor ({n} pencereden).", size=8, color=INK_2)

    # --- 2. Bütünlük ---------------------------------------------------------------
    pdf.heading("Dosya bütünlüğü ve teknik bilgiler")
    grouped = " ".join(result.sha256[i:i + 8] for i in range(0, len(result.sha256), 8))
    x, y = pdf.l_margin, pdf.get_y()
    with pdf.use_pattern(LinearGradient(x, y, x + pdf.content_width, y, [NAVY, BLUE_DARK])):
        pdf.rect(x, y, pdf.content_width, 17, style="F", round_corners=True, corner_radius=3)
    pdf.set_xy(x + 5, y + 2.8)
    pdf.set_font("DejaVu", "B", 7)
    pdf.set_text_color(190, 214, 245)
    pdf.set_char_spacing(0.8)
    pdf.cell(0, 4, "SHA-256 PARMAK İZİ")
    pdf.set_char_spacing(0)
    pdf.set_xy(x + 5, y + 8)
    pdf.set_font("DejaVuMono", size=10)
    pdf.set_text_color(*WHITE)
    pdf.cell(0, 6, grouped)
    pdf.set_text_color(*INK)
    pdf.set_xy(pdf.l_margin, y + 19)
    pdf.paragraph(
        "Özet, dosyanın hiçbir işlem yapılmadan önceki baytlarından hesaplanır. Aynı dosya her zaman aynı "
        "özeti verir; tek bir bayt değişirse özet tamamen değişir. Dosyanın bu rapordaki dosyayla aynı "
        "olduğu bu değerle doğrulanabilir.",
        size=8, color=INK_2,
    )
    pdf.ln(3)
    pdf.rows(metadata_rows(meta), headings=("Alan", "Değer"))

    # --- 3. Bulgular ---------------------------------------------------------------
    pdf.heading("Adli bulgular ve kayıt kalitesi")
    pdf.paragraph(FORENSIC_NOTICE, size=8, color=INK_2)
    pdf.ln(2)
    if findings:
        for f in findings:
            pdf.callout(f["message"], f["severity"], SEVERITY_TR.get(f["severity"], f["severity"]))
    else:
        pdf.callout("Herhangi bir adli bulgu veya kalite sorunu tespit edilmedi.", "ok")
    pdf.ln(1)
    pdf.rows(signal_rows(result.signal), headings=("Ses seviyesi", "Değer"))
    pdf.rows_side_by_side((("Frekans bandı", "Enerji payı"), band_rows(result.spectral["band_energy"])),
                          (("Sıra", "Baskın frekans"), dominant_rows(result.spectral["dominant_frequencies"])))

    # --- 4. Grafikler --------------------------------------------------------------
    if len(result.y):
        if pdf.get_y() > 60:
            pdf.add_page()  # üç grafik aynı sayfada dursun
        pdf.heading("Ses grafikleri")
        pdf.png(plots.waveform_png(result.y, result.sr),
                "Dalga formu: zamana göre genlik (uzun kayıtlarda her noktanın en düşük ve en yüksek değeri).")
        pdf.png(plots.spectrogram_png(result.y, result.sr),
                "Log-Mel spektrogram: hangi anda hangi frekansta ne kadar enerji olduğu; parlak renk daha güçlü.")
        pdf.png(plots.mfcc_png(result.y, result.sr),
                "MFCC: modelin kullandığı ses özellikleri (1-39; genel seviye olan 0. katsayı gösterilmiyor). "
                "Kırmızı pozitif, mavi negatif değer.")

    # --- 5. Etiketler --------------------------------------------------------------
    tags = tag_rows(meta)
    if tags:
        pdf.heading("Dosyaya gömülü etiketler")
        pdf.rows(tags, headings=("Alan", "Değer"))

    return bytes(pdf.output())
