"""End-to-end tests of the Streamlit app: the real script, run headless."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run_app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def page_html(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_app_starts_without_input():
    at = run_app()
    assert not at.exception
    page = page_html(at)
    assert "SoundScape AI" in page  # header
    assert "Tanıdığı ortamlar" in page  # welcome screen with the five scenes
    assert 'class="ss-hero"' not in page  # nothing analysed yet


def test_example_signal_end_to_end():
    """Choose the example, analyse it: prediction, charts, integrity, PDF."""
    at = run_app()
    at.radio[0].set_value("🧪 Örnek sinyal").run()
    at.button(key="example").click().run()
    assert not at.exception
    assert not at.error

    page = page_html(at)
    assert "Tahmin edilen ortam" in page  # result card
    assert "güven" in page
    assert '<div class="ss-kpi-label">İncelenen pencere</div><div class="ss-kpi-value">2</div>' in page
    assert "Demo modu" in page  # no trained model in the test environment
    assert len(at.code[0].value) == 64  # SHA-256 shown
    assert len(at.tabs) == 5
    downloads = at.get("download_button")
    assert len(downloads) == 2  # PDF and JSON
