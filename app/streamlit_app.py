"""SoundScape AI: Streamlit kullanıcı arayüzü (sorumlu: 3. kişi).

Proje klasöründen çalıştırma:  streamlit run app/streamlit_app.py

Akış: dosya yükleme, mikrofon kaydı ya da yapay örnek ses
-> ``soundscape.engine.analyze_bytes`` (bütünlük, metadata, adli inceleme,
kalite, spektrum, tahmin) -> sonuç kartı ve sekmeler -> PDF / JSON rapor.

Görünüm ``soundscape.ui`` içinde (stil dosyası ve HTML parçaları), yazılar
``soundscape.report.presentation`` içinde, grafikler
``soundscape.report.plots`` içindedir; bu dosya yalnızca sayfayı düzenler.
"""

from __future__ import annotations

import inspect
import io
import itertools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import streamlit as st  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from soundscape.audio.preprocess import AudioError  # noqa: E402
from soundscape.config import (  # noqa: E402
    CLIP_SECONDS,
    MIN_CONFIDENCE,
    MIN_MARGIN,
    MIN_SECONDS,
    SUPPORTED_EXTENSIONS,
)
from soundscape.engine import ENGINE_VERSION, AnalysisResult, analyze_bytes  # noqa: E402
from soundscape.models.predict import model_info, model_metrics  # noqa: E402
from soundscape.report import plots  # noqa: E402
from soundscape.report.pdf_report import build_pdf_report  # noqa: E402
from soundscape.report.presentation import (  # noqa: E402
    DEMO_NOTICE,
    DISCLAIMER,
    FORENSIC_NOTICE,
    all_findings,
    dominant_rows,
    fmt_duration,
    fmt_size,
    metadata_rows,
    prediction_notice,
    signal_rows,
    tag_rows,
)
from soundscape.ui import components as ui  # noqa: E402
from soundscape.ui.style import CSS, uploader_css  # noqa: E402

LOGO = ROOT / "app" / "assets" / "logo.svg"
SOURCE_FILE = "📁 Dosya yükle"
SOURCE_MIC = "🎙️ Mikrofonla kaydet"
SOURCE_EXAMPLE = "🧪 Örnek sinyal"
RECORD_SAMPLE_RATE = 44_100  # eğitim kayıtları 44,1 kHz ile alınmıştı
PLOT_CONFIG = {"displaylogo": False}

st.set_page_config(page_title="SoundScape AI", page_icon="🎧", layout="wide")


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# --- Önbelleğe alınan işler ---------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=6)
def analyze(data: bytes, file_name: str, model_version: str) -> AnalysisResult:
    """Bütün analiz; ``model_version`` önbellek anahtarında olduğu için yeni model gelince sonuç yenilenir."""
    return analyze_bytes(data, file_name)


@st.cache_data(show_spinner=False, max_entries=6)
def signal_figures(sha256: str, _y: np.ndarray, sr: int) -> dict:
    return {
        "waveform": plots.waveform_figure(_y, sr),
        "spectrogram": plots.spectrogram_figure(_y, sr),
        "mfcc": plots.mfcc_figure(_y, sr),
    }


@st.cache_data(show_spinner=False, max_entries=6)
def pdf_report(sha256: str, model_version: str, _result: AnalysisResult) -> bytes:
    return build_pdf_report(_result)


@st.cache_data(show_spinner=False)
def example_wav(seconds: float = 15.0, sr: int = RECORD_SAMPLE_RATE) -> bytes:
    """Yapay bir deneme sinyali: alçak uğultu, geniş bantlı hışırtı, bir vızıltı ve kısa bip sesleri.
    Gerçek bir yerin kaydı DEĞİLDİR."""
    rng = np.random.default_rng(2204)
    t = np.arange(int(seconds * sr)) / sr
    rumble = lfilter([1.0], [1.0, -0.995], rng.standard_normal(t.size)) * 0.004
    hiss = 0.01 * rng.standard_normal(t.size)
    hum = 0.03 * np.sin(2 * np.pi * 120 * t)
    beeps = 0.05 * np.sin(2 * np.pi * 1800 * t) * ((t % 3.0) < 0.25)
    y = np.clip(rumble + hiss + hum + beeps, -1, 1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def safe_stem(file_name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", Path(file_name).stem).strip("_") or "kayit"


def table(rows: list[tuple[str, str]], columns: tuple[str, str]) -> None:
    st.dataframe(pd.DataFrame(rows, columns=list(columns)), hide_index=True,
                 height=35 * (len(rows) + 1) + 3)  # bütün satırlar görünsün, iç kaydırma çubuğu çıkmasın


_card_ids = itertools.count()  # betik her çalıştığında baştan sayar, böylece anahtarlar sabit kalır


def card():
    """Beyaz, gölgeli kart görünümlü kap; görünümü ``st-key-ss-card`` sınıfıyla style.py'de."""
    return st.container(border=True, key=f"ss-card-{next(_card_ids)}")


def chart(fig, caption: str = "") -> None:
    with card():
        st.plotly_chart(fig, config=PLOT_CONFIG)
        if caption:
            st.caption(caption)


# --- Kenar çubuğu ------------------------------------------------------------------
def sidebar() -> dict:
    st.logo(str(LOGO), size="large")
    with st.sidebar:
        html('<div class="ss-h" style="margin-top:0">SoundScape AI</div>'
             '<div class="ss-sub">Ses kaydından ortam türü tahmini ve adli ses analizi</div>')

        st.subheader("Model")
        error = None
        try:
            info = model_info()
        except Exception as exc:  # örneğin başka bir özellik sürümüyle eğitilmiş model
            info, error = {"is_demo": True, "version": "broken"}, exc
        html(ui.model_status(info))
        if error is not None:
            st.error(f"Model dosyası yüklenemedi: {error}")
        elif not info["is_demo"]:
            scores = ui.model_scores(model_metrics())
            if scores:
                with st.expander("Modelin başarısı"):
                    html(scores)
                    st.caption("Karşılaştırma, karışıklık matrisi ve hata analizi: "
                               "docs/sonuclar/ozet.md")

        st.subheader("Desteklenen sesler")
        st.markdown(
            f"- **Biçimler:** {', '.join(e.upper() for e in SUPPORTED_EXTENSIONS)}\n"
            f"- **Süre:** en az {MIN_SECONDS:.0f} sn, önerilen 10 sn ve üstü\n"
            f"- **Boyut:** en fazla {st.get_option('server.maxUploadSize')} MB\n"
            f"- Uzun kayıtlar {CLIP_SECONDS:.0f} sn'lik pencerelerle incelenir"
        )
        with st.expander("Nasıl çalışır?"):
            st.markdown(
                "1. Dosyanın **SHA-256** özeti, hiçbir işlem yapılmadan önce alınır.\n"
                "2. Teknik bilgiler ve gömülü etiketler okunur, **adli bulgular** çıkarılır.\n"
                "3. Ses tek kanala ve 22 050 Hz'e çevrilir, 10 sn'lik pencerelere bölünür.\n"
                "4. Her pencereden **MFCC** ve spektral özellikler çıkarılır; model her ortam "
                "için bir olasılık verir. Sonuç pencerelerin ortalamasıdır.\n"
                "5. En yüksek olasılık düşükse ya da ilk iki ortam birbirine yakınsa "
                "**belirsiz tahmin** uyarısı gösterilir.\n"
                "6. Ses, eğitim kayıtlarının hiçbirine benzemiyorsa ortam adı verilmez; "
                "**tanınmayan ses** yazılır."
            )
        st.caption(f"Analiz motoru {ENGINE_VERSION}")
    return info


# --- Ses girişi ---------------------------------------------------------------------
def get_input() -> tuple[bytes, str] | None:
    """Seçilen ses (baytlar, dosya adı) olarak; henüz ses verilmediyse None."""
    html(ui.section("🎧", "Sesi verin", "Dosya yükleyin, mikrofonla kaydedin ya da örnek sinyali deneyin"))
    with card():
        return _input_widgets()


def _input_widgets() -> tuple[bytes, str] | None:
    source = st.radio("Ses kaynağı", [SOURCE_FILE, SOURCE_MIC, SOURCE_EXAMPLE], horizontal=True,
                      label_visibility="collapsed")
    if source == SOURCE_FILE:
        uploaded = st.file_uploader(
            "Ses dosyası yükleyin", type=list(SUPPORTED_EXTENSIONS), label_visibility="collapsed",
            help="Dosya sunucuda yalnızca analiz süresince geçici olarak tutulur.",
        )
        return (uploaded.getvalue(), uploaded.name) if uploaded is not None else None

    if source == SOURCE_MIC:
        kwargs = {}
        if "sample_rate" in inspect.signature(st.audio_input).parameters:
            kwargs["sample_rate"] = RECORD_SAMPLE_RATE
        recording = st.audio_input("Kaydı başlatmak için mikrofona tıklayın", **kwargs)
        st.caption("En az 10 saniye kaydetmeniz önerilir. Tarayıcı mikrofon izni isteyecektir.")
        return (recording.getvalue(), "mikrofon_kaydi.wav") if recording is not None else None

    st.caption("Uygulamayı denemek için yapay bir test sinyali: uğultu, cızırtı, sabit bir ton "
               "ve kısa bip sesleri. Gerçek bir ortam kaydı değildir.")
    if st.button("▶ Örnek sinyali analiz et", type="primary", key="example"):
        st.session_state["example_requested"] = True
    if st.session_state.get("example_requested"):
        return example_wav(), "ornek_sentetik_sinyal.wav"
    return None


def welcome() -> None:
    html(ui.section("🌍", "Tanıdığı ortamlar", "Model, kaydın bu beş ortamdan hangisine en çok benzediğini söyler"))
    html(ui.scene_cards())
    html(ui.section("🧭", "Analiz adımları", "Her kayıt aynı sırayla incelenir"))
    html(ui.pipeline())


# --- Sonuçlar -----------------------------------------------------------------------
def summary(result: AnalysisResult) -> None:
    pred = result.prediction
    meta = result.metadata
    warnings = [f for f in all_findings(result) if f["severity"] == "warning"]
    html(ui.result_hero(pred, len(warnings)))
    items = [
        ("Kayıt süresi", fmt_duration(len(result.y) / result.sr), "⏱️"),
        ("İncelenen pencere", str(pred["n_clips"]), "🪟"),
        ("Biçim", str(meta.get("detected_container") or meta.get("extension") or "-").upper(), "💾"),
        ("Örnekleme hızı", f"{meta['sample_rate'] / 1000:g} kHz" if meta.get("sample_rate") else "-", "📶"),
        ("Dosya boyutu", fmt_size(meta.get("file_size_bytes", 0)), "📦"),
        ("Tahmin süresi", f"{pred['elapsed_seconds']:.2f} sn", "⚡"),
    ]
    html(ui.kpis(items))
    if pred["is_demo"]:
        html(ui.finding("warning", DEMO_NOTICE))
    if notice := prediction_notice(pred):
        html(ui.finding("warning", notice))


def tab_prediction(result: AnalysisResult) -> None:
    pred = result.prediction
    duration = len(result.y) / result.sr
    html(ui.section("📊", "Ortamların olasılıkları",
                    "Ses tanınmadı: aşağıdaki oranlar bu kayıtta güvenilir değil" if pred["unfamiliar"]
                    else "Model her ortam için bir olasılık verir; toplamları %100"))
    chart(plots.probability_figure(pred["probabilities"]),
          f"Tahmin {pred['n_clips']} pencerenin ortalamasıdır. Belirsizlik uyarısı, en yüksek olasılık "
          f"%{MIN_CONFIDENCE * 100:.0f} altındaysa ya da ilk iki ortam arasındaki fark "
          f"{MIN_MARGIN * 100:.0f} puandan azsa gösterilir.")
    if pred["n_clips"] > 1:
        html(ui.section("⏱️", "Zaman içinde tahmin", "Her 10 saniyelik pencerenin sonucu; koyu renk daha olası"))
        chart(plots.timeline_figure(pred, duration))
        with st.expander("Tablo olarak göster"):
            names, windows, P = plots.window_matrix(pred, duration)
            st.dataframe(pd.DataFrame(P.T, index=windows, columns=names).map(lambda p: f"%{p * 100:.0f}"))


def tab_signal(result: AnalysisResult) -> None:
    figures = signal_figures(result.sha256, result.y, result.sr)
    html(ui.section("〰️", "Dalga formu", "Zamana göre ses şiddeti"))
    chart(figures["waveform"], "Uzun kayıtlarda her nokta bir aralığın en düşük ve en yüksek değeridir. "
                               "Üzerine gelince değeri görünür; sürükleyerek yakınlaştırın, çift tıklayıp geri dönün.")
    html(ui.section("🌈", "Log-Mel spektrogram", "Hangi anda hangi frekansta ne kadar enerji var"))
    chart(figures["spectrogram"], "Parlak renk daha güçlü, koyu renk daha sessiz. Frekans ekseni insan kulağına uygun Mel ölçeğindedir: "
                                  "trafik ve metro alt bölgede, kuş ve yaprak sesi üst bölgede iz bırakır.")
    html(ui.section("🎼", "MFCC", "Modelin kullandığı ses özellikleri"))
    chart(figures["mfcc"], "Her satır bir katsayı; kırmızı pozitif, mavi negatif değer. Genel ses seviyesini "
                           "taşıyan 0. katsayı gösterilmiyor; diğerlerinden çok büyük olan 1. katsayı ölçeği aşabilir.")


def tab_integrity(result: AnalysisResult) -> None:
    html(ui.section("🔐", "Dosya bütünlüğü", "Dosyanın hiçbir işlem yapılmadan önceki baytlarından"))
    html(ui.hash_card(result.sha256))
    st.caption("Aynı dosya her zaman aynı özeti verir; tek bir bayt değişirse özet tamamen değişir.")
    with st.expander("📋 Özeti kopyala"):
        st.code(result.sha256, language=None)
    html(ui.section("🧾", "Teknik bilgiler", "Dosya başlığından ve içeriğinden okunan özellikler"))
    table(metadata_rows(result.metadata), ("Alan", "Değer"))
    html(ui.section("🏷️", "Gömülü etiketler", "Dosyaya yazılmış sanatçı, yazılım, tarih gibi alanlar"))
    tags = tag_rows(result.metadata)
    if tags:
        table(tags, ("Alan", "Değer"))
    else:
        html(ui.finding("info", "Dosyada gömülü etiket yok."))


def tab_forensics(result: AnalysisResult) -> None:
    findings = all_findings(result)
    html(ui.section("🕵️", "Adli bulgular", FORENSIC_NOTICE))
    if not findings:
        html(ui.finding("ok", "Herhangi bir adli bulgu veya kalite sorunu tespit edilmedi."))
    html("".join(ui.finding(f["severity"], f["message"]) for f in findings))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        html(ui.section("🔊", "Ses seviyesi", "Özgün örnekleme hızında ölçülür"))
        table(signal_rows(result.signal), ("Ölçüm", "Değer"))
    with c2:
        html(ui.section("🎚️", "Frekans bantları", "Enerjinin bantlara dağılımı"))
        chart(plots.band_figure(result.spectral["band_energy"]))
        html(ui.section("📍", "Baskın frekanslar", "En güçlü tepe noktaları"))
        table(dominant_rows(result.spectral["dominant_frequencies"]), ("Sıra", "Frekans"))


def tab_report(result: AnalysisResult, model_version: str) -> None:
    html(ui.section("📄", "Analiz raporu", "Sonuçları paylaşmak ve saklamak için indirin"))
    stem = safe_stem(result.file_name)
    with st.spinner("PDF raporu hazırlanıyor..."):
        pdf = pdf_report(result.sha256, model_version, result)
    c1, c2 = st.columns(2, gap="medium")
    with c1, card():
        html(ui.report_card("📄", "PDF analiz raporu",
                            f"Yazdırmaya ve paylaşmaya hazır, Türkçe rapor ({fmt_size(len(pdf))}).",
                            ["Ortam tahmini", "Olasılık grafiği", "Pencere tablosu", "SHA-256", "Metadata",
                             "Adli bulgular", "Dalga formu", "Spektrogram", "MFCC"]))
        st.download_button("📥 PDF raporu indir", data=pdf, file_name=f"soundscape_rapor_{stem}.pdf",
                           mime="application/pdf", type="primary", width="stretch")
    with c2, card():
        html(ui.report_card("🧾", "Ham sonuçlar (JSON)",
                            "Aynı sonuçlar, başka programların okuyabileceği biçimde.",
                            ["Olasılıklar", "Pencere sonuçları", "Metadata", "Bulgular", "Spektral ölçümler"]))
        st.download_button("📥 JSON indir", data=result.to_json(indent=2).encode("utf-8"),
                           file_name=f"soundscape_sonuc_{stem}.json", mime="application/json",
                           width="stretch")


# --- Sayfa -------------------------------------------------------------------------
html(f"<style>{CSS}{uploader_css(SUPPORTED_EXTENSIONS, st.get_option('server.maxUploadSize'))}</style>")
info = sidebar()
html(ui.header())
html(ui.disclaimer(DISCLAIMER))

given = get_input()
if given is None:
    welcome()
    html(ui.footer(ENGINE_VERSION))
    st.stop()

data, file_name = given
if not data:
    st.error("Dosya boş: içinde ses verisi yok.", icon="🚫")
    st.stop()
st.audio(data)

try:
    with st.spinner("Ses analiz ediliyor: bütünlük, metadata, spektrum ve ortam tahmini..."):
        result = analyze(data, file_name, info["version"])
except AudioError as exc:
    st.error(f"Bu ses analiz edilemiyor: {exc}", icon="🚫")
    st.stop()
except Exception as exc:
    if info["version"] == "broken":
        st.error("Model dosyası yüklenemediği için analiz yapılamadı (kenar çubuğuna bakın).", icon="🚫")
    else:
        st.error("Dosya okunamadı. Bozuk ya da desteklenmeyen bir biçimde olabilir.", icon="🚫")
    with st.expander("Teknik ayrıntı"):
        st.exception(exc)
    st.stop()

summary(result)
tabs = st.tabs(["📊 Tahmin", "🔊 Ses grafikleri", "🔐 Bütünlük ve metadata", "🕵️ Adli analiz", "📄 Rapor"])
with tabs[0]:
    tab_prediction(result)
with tabs[1]:
    tab_signal(result)
with tabs[2]:
    tab_integrity(result)
with tabs[3]:
    tab_forensics(result)
with tabs[4]:
    tab_report(result, info["version"])
html(ui.footer(ENGINE_VERSION))
