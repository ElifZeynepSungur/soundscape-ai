"""Uygulamanın HTML parçaları: kaçışlama (escape) ve içerik."""

from soundscape.config import CLASSES
from soundscape.ui import components as ui


def prediction(label="forest_path", confidence=0.81, uncertain=False, is_demo=False):
    return {"label": label, "confidence": confidence, "uncertain": uncertain, "is_demo": is_demo}


def test_html_is_single_line():
    # Markdown, girintili bir HTML satırını kod bloğuna çevirirdi.
    for markup in (ui.header(), ui.pipeline(), ui.scene_cards(), ui.result_hero(prediction(), 0)):
        assert "\n" not in markup


def test_file_text_is_escaped():
    assert "<script>" not in ui.finding("warning", "<script>alert(1)</script>")
    assert "<b>" not in ui.kpis([("<b>", "<i>")])


def test_scene_cards_show_every_class():
    cards = ui.scene_cards()
    assert cards.count("ss-scene") == len(CLASSES)


def test_result_hero_badges():
    clear = ui.result_hero(prediction(), 0)
    assert "Orman" in clear and "%81" in clear
    assert "Net tahmin" in clear and "Adli uyarı yok" in clear
    doubtful = ui.result_hero(prediction(confidence=0.35, uncertain=True, is_demo=True), 2)
    assert "Demo modu" in doubtful and "Belirsiz tahmin" in doubtful and "2 adli uyarı" in doubtful


def test_hash_card_groups_digest():
    digest = "a" * 64
    card = ui.hash_card(digest)
    assert ("a" * 8 + " ") * 7 + "a" * 8 in card


def test_model_status():
    assert "Demo modu" in ui.model_status({"is_demo": True, "version": "demo"})
    trained = ui.model_status({"is_demo": False, "version": "1", "model_name": "SVM", "accuracy": 0.9})
    assert "SVM" in trained and "%90" in trained
    assert "yüklenemedi" in ui.model_status({"is_demo": True, "version": "broken"})


def test_model_scores():
    assert ui.model_scores({}) == ""
    metrics = {"labels": ["home", "office"], "split": {"test": 60},
               "test": {"home": {"recall": 0.79}, "office": {"recall": 0.9}}}
    scores = ui.model_scores(metrics)
    assert scores.count('class="ss-score"') == 2 and "%79" in scores and "<b>60</b>" in scores
    assert "\n" not in scores


def test_kpi_unit_is_split_and_escaped():
    markup = ui.kpis([("Süre", "10.0 sn"), ("Biçim", "WAV"), ("Uzun", "1 dk 05 sn"), ("<b>", "1 <i>")])
    assert '10.0<span class="ss-kpi-unit"> sn</span>' in markup
    assert '<div class="ss-kpi-value">WAV</div>' in markup
    assert '<div class="ss-kpi-value">1 dk 05 sn</div>' in markup
    assert "<i>" not in markup and "<b>" not in markup
