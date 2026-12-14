"""Streamlit uygulamasının uçtan uca testleri: gerçek betik, ekransız (headless) çalıştırılır."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from soundscape.models.predict import model_info

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run_app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def page_html(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_app_starts_without_input():
    at = run_app()
    assert not at.exception
    page = page_html(at)
    assert "SoundScape AI" in page  # başlık
    assert "Tanıdığı ortamlar" in page  # beş ortamı gösteren karşılama ekranı
    assert 'class="ss-hero"' not in page  # henüz hiçbir şey analiz edilmedi


def test_example_signal_end_to_end():
    """Örnek sesi seç, analiz et: tahmin, grafikler, bütünlük, PDF."""
    at = run_app()
    at.radio[0].set_value("🧪 Örnek sinyal").run()
    at.button(key="example").click().run()
    assert not at.exception
    assert not at.error

    page = page_html(at)
    assert "Tahmin edilen ortam" in page  # sonuç kartı
    assert "güven" in page
    assert '<div class="ss-kpi-label">İncelenen pencere</div><div class="ss-kpi-value">2</div>' in page
    info = model_info()  # depoda eğitilmiş model varsa onun adı, yoksa demo modu görünür
    assert ("Demo modu" if info["is_demo"] else info["model_name"]) in page
    assert len(at.code[0].value) == 64  # SHA-256 özeti gösteriliyor
    assert len(at.tabs) == 5
    downloads = at.get("download_button")
    assert len(downloads) == 2  # PDF ve JSON
