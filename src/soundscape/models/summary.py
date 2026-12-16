"""Eğitim sonuçlarının okunabilir özeti: ``docs/sonuclar/ozet.md``.

``train.py`` klasöre ``sonuclar.json``, CNN deneyi (``cnn.py``) varsa
``cnn.json`` yazar; bu modül ikisini birleştirip tek bir Markdown özeti
üretir. Özet her eğitimden sonra yeniden yazılır, elle düzenlenmez.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from soundscape.config import CLASS_NAMES_TR, RESULTS_DIR


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _num(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{x:.{digits}f}".replace(".", ",")


def _pct(x: float | None, digits: int = 1) -> str:
    return "–" if x is None else "%" + _num(100 * x, digits)


def _name(label: str) -> str:
    return CLASS_NAMES_TR.get(label, label)


def write_summary(results_dir: Path = RESULTS_DIR) -> Path | None:
    """``ozet.md`` dosyasını yazar; ``sonuclar.json`` yoksa hiçbir şey yapmaz."""
    results = _load(results_dir / "sonuclar.json")
    if results is None:
        return None
    cnn = _load(results_dir / "cnn.json")
    m = results["metrics"]
    split, test, th = m["split"], m["test"], m["thresholds"]
    winner = results["model_name"]

    lines = [
        "# Model sonuçları",
        "",
        "Bu dosya `python -m soundscape.models.train` (ve CNN deneyi için "
        "`python -m soundscape.models.cnn`) tarafından üretilir; elle düzenlemeyin.",
        "",
        "## Veri bölme",
        "",
        f"{split['groups']} farklı kayıt yerinden {split['train'] + split['val'] + split['test']} "
        f"kayıt: eğitim **{split['train']}**, doğrulama **{split['val']}**, test **{split['test']}**. "
        "Aynı yerde yapılmış kayıtlar her zaman aynı bölümde; böylece model test "
        "sırasında daha önce \"duyduğu\" bir yeri tanıyarak yüksek puan alamaz.",
        "",
        "## Modellerin karşılaştırılması (doğrulama verisi)",
        "",
        "| Model | Çapraz doğrulama makro F1 | Doğrulama makro F1 | Doğrulama doğruluğu |",
        "|---|---|---|---|",
    ]
    for c in m["candidates"].values():
        mark = " (seçildi)" if c["model"] == winner else ""
        lines.append(f"| {c['model']}{mark} | {_num(c['cv_macro_f1'])} | "
                     f"{_num(c['val_macro_f1'])} | {_pct(c['val_accuracy'])} |")
    if cnn:
        lines.append(f"| CNN, Log-Mel (deney) | – | {_num(cnn['val_macro_f1'])} | "
                     f"{_pct(cnn['val_accuracy'])} |")
    lines += [
        "",
        f"Kazanan, doğrulama makro F1 değeri en yüksek olan model: **{winner}**. "
        "Makro F1, her ortamın başarısını eşit ağırlıkla ortalar; örneği az olan "
        "ortamlardaki hatalar da sonuca yansır.",
        "",
        f"## Test sonucu: {winner}",
        "",
        f"Model, eğitim + doğrulama verisiyle yeniden eğitildi ve hiç görmediği "
        f"{split['test']} test kaydında **bir kez** denendi: doğruluk "
        f"**{_pct(test['accuracy'])}**, makro F1 **{_num(test['macro avg']['f1-score'])}**.",
        "",
        "| Ortam | Kesinlik | Duyarlılık | F1 | Test kaydı |",
        "|---|---|---|---|---|",
    ]
    for label in m["labels"]:
        r = test[label]
        lines.append(f"| {_name(label)} | {_pct(r['precision'], 0)} | {_pct(r['recall'], 0)} | "
                     f"{_num(r['f1-score'])} | {r['support']:.0f} |")
    lines += [
        "",
        "Kesinlik: model bu ortamı dediğinde ne kadar haklı. Duyarlılık: bu "
        "ortamdaki kayıtların ne kadarını buldu.",
        "",
        "![Karışıklık matrisi](karisiklik_matrisi.png)",
        "",
        "Satırlar gerçek ortamı, sütunlar modelin tahminini gösterir; köşegen "
        "doğru tahminlerdir.",
        "",
    ]
    if cnn:
        lines += [
            "## CNN deneyi (Log-Mel spektrogram)",
            "",
            f"Aynı bölmeyle, spektrogram görüntüsünden doğrudan öğrenen küçük bir "
            f"evrişimli sinir ağı (CNN) da eğitildi ({cnn['epochs_run']} tur, en iyi tur "
            f"{cnn['best_epoch']}). Test sonucu: doğruluk **{_pct(cnn['test_accuracy'])}**, "
            f"makro F1 **{_num(cnn['test_macro_f1'])}** "
            f"({winner}: {_pct(test['accuracy'])} ve {_num(test['macro avg']['f1-score'])}).",
            "",
            "| Ortam | CNN F1 | " + winner + " F1 |",
            "|---|---|---|",
        ]
        for label in m["labels"]:
            lines.append(f"| {_name(label)} | {_num(cnn['test_f1'].get(label))} | "
                         f"{_num(test[label]['f1-score'])} |")
        lines += [
            "",
            cnn.get("note", ""),
            "",
            "![CNN karışıklık matrisi](cnn_karisiklik_matrisi.png)",
            "",
        ]
    lines += [
        "## Düşük güven uyarısı",
        "",
        f"Önerilen eşikler: en yüksek olasılık **{_pct(th['min_confidence'], 0)}** altında "
        f"ya da ilk iki ortamın farkı **{_num(100 * th['min_margin'], 0)} puan** altında ise "
        f"sonuç \"belirsiz\" sayılır. Eşikler, eğitim + doğrulama verisindeki {th.get('n', '')} "
        "kaydın çapraz doğrulama tahminlerinden seçildi (her kayıt, kendi kayıt yerini "
        "görmemiş bir modelle tahmin edildi): uyarı çıkmayan tahminlerin en az %95'i "
        "doğru olsun, ama olabildiğince az tahmin belirsiz sayılsın.",
        "",
        "| | Çapraz doğrulama | Test |",
        "|---|---|---|",
        f"| Uyarı çıkmayan tahminler | {_pct(th['coverage'], 0)} | {_pct(th.get('test_coverage'), 0)} |",
        f"| Bunların doğruluğu | {_pct(th['accuracy_sure'])} | {_pct(th.get('test_accuracy_sure'))} |",
        f"| Belirsiz sayılanların doğruluğu | {_pct(th['accuracy_uncertain'])} | "
        f"{_pct(th.get('test_accuracy_uncertain'))} |",
        "",
    ]
    if "familiarity" in m:
        fam = m["familiarity"]
        lines += [
            "## Tanınmayan ses kontrolü",
            "",
            "Model her kayda beş ortamdan birini söylemek zorundadır; eğitim kayıtlarının "
            "hiçbirine benzemeyen bir seste bu cevap anlamsız olur, ama olasılık yine "
            "yüksek çıkar. Bu yüzden kaydın en yakın eğitim kaydına uzaklığı ölçülür ve "
            f"**{_num(fam['limit'], 1)}** sınırı aşılırsa uygulama ortam söylemez. Sınır, "
            f"görülmemiş yerlerdeki gerçek kayıtların {_pct(fam['coverage'], 0)}'i altında "
            f"kalacak biçimde seçildi. Testte sınırı aşan kayıt "
            f"oranı {_pct(fam['test_unfamiliar'])}. Yukarıdaki test sütununda bu kayıtlar da belirsiz sayılır.",
            "",
        ]
    if "seconds_per_file" in m:
        lines += [
            "## Süre",
            "",
            f"10 saniyelik bir dosya için ortalama **{_num(m['seconds_per_file'])} sn**: "
            f"dosyayı okuma, özellik çıkarma ve tahmin dahil ({m['timed_files']} test dosyası). "
            f"Yalnızca modelin tahmini kayıt başına "
            f"{_num(m['candidates'][m['winner']]['model_ms_per_clip'])} ms sürüyor; "
            "zamanın neredeyse tamamı sesi okuma ve özellik çıkarmada geçiyor.",
            "",
        ]
    wrong = results.get("misclassified") or []
    if wrong:
        lines += [
            "## En emin olduğu yanlış tahminler",
            "",
            "Dinleyip tartışmak için: model bu kayıtlarda yüksek olasılıkla yanıldı.",
            "",
            "| Dosya | Gerçek | Tahmin | Güven |",
            "|---|---|---|---|",
        ]
        for row in wrong:
            lines.append(f"| `{Path(row['path']).name}` | {_name(row['true'])} | "
                         f"{_name(row['predicted'])} | {_pct(row['confidence'], 0)} |")
        lines += ["", "Tam liste: [yanlis_tahminler.csv](yanlis_tahminler.csv)", ""]

    out = results_dir / "ozet.md"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return out
