"""Veri seti kalite kontrolleri ve veri seti raporu (sorumlu: 1. kişi).

Çalıştırma:  python -m soundscape.data.validate      (soundscape.data.organize'dan sonra)
Proje raporu için docs/dataset_report.md dosyasını yazar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from soundscape.audio.preprocess import AudioError, load_audio
from soundscape.config import CLASS_NAMES_TR, MANIFEST_PATH, PROJECT_ROOT

REPORT_PATH = PROJECT_ROOT / "docs" / "dataset_report.md"
EXCLUSION_REASONS_TR = {
    "duplicate_of": "Bayt bayt aynı kopya",
    "annotated_error": "Veri setinde kayıt hatası işaretli",
    "invalid": "Okunamıyor, çok kısa ya da sessiz",
    "missing": "Dosya indirilmemiş",
}


def validate_file(path: str | Path) -> str:
    """``"ok"`` ya da dosyanın neden kullanılamadığını anlatan kısa bir neden döndürür.

    ``load_audio`` kontrolleri sayesinde okunamayan, boş, çok kısa, sessiz ve
    NaN içeren dosyaları yakalar.
    """
    try:
        load_audio(path)
    except AudioError as exc:
        return f"invalid: {exc}"
    return "ok"


def dataset_report(manifest_path: str | Path = MANIFEST_PATH) -> dict[str, Any]:
    """Sınıf başına sayılar, nedenlerine göre atılan kayıtlar, katmanlara dağılım ve sızıntı kontrolü."""
    m = pd.read_csv(manifest_path)
    ok = m[m["status"] == "ok"]
    reason = m["status"].str.split(":").str[0]  # "duplicate_of:x" -> "duplicate_of" (yalnızca neden kodu)

    per_class = (
        m.assign(usable=m["status"] == "ok")
        .groupby("label")
        .agg(total=("status", "size"), usable=("usable", "sum"), locations=("group_id", "nunique"))
    )
    per_class["minutes"] = (ok.groupby("label")["duration"].sum() / 60).round(1)
    per_class = per_class.fillna(0)

    per_fold = ok.groupby(["fold", "label"]).size().unstack(fill_value=0)
    folds_per_location = ok.groupby("group_id")["fold"].nunique()

    return {
        "n_total": int(len(m)),
        "n_usable": int(len(ok)),
        "per_class": per_class.astype({"total": int, "usable": int, "locations": int}).to_dict("index"),
        "exclusions": {k: int(v) for k, v in reason[reason != "ok"].value_counts().items()},
        "per_fold": {int(f): {k: int(v) for k, v in row.items()} for f, row in per_fold.iterrows()},
        "locations_in_several_folds": int((folds_per_location > 1).sum()),
        "unknown_fold": int((ok["fold"] == 0).sum()),
        "fold_fixes": [
            {"label": label, "group_id": gid, "fold_source": src, "fold": int(fold), "clips": int(n)}
            for (label, gid, src, fold), n in ok[~ok["fold_source"].isin(["official", "location"])]
            .groupby(["label", "group_id", "fold_source", "fold"]).size().items()
        ],
    }


def format_report(report: dict[str, Any]) -> str:
    """``dataset_report`` sonucunun docs/ klasörü için Markdown hâli."""
    lines = [
        "# Veri seti raporu",
        "",
        "`data/manifest.csv` dosyasından `python -m soundscape.data.validate` komutuyla üretildi.",
        "Kaynak: TUT Acoustic Scenes 2017, geliştirme veri seti (Zenodo 400515), beş sınıf.",
        "",
        f"**Kullanılabilir kayıt:** {report['n_usable']} / {report['n_total']}",
        "",
        "## Sınıflara göre",
        "",
        "| Sınıf | Türkçe adı | Kayıt | Kullanılabilir | Kayıt yeri | Dakika |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, row in report["per_class"].items():
        lines.append(
            f"| `{label}` | {CLASS_NAMES_TR.get(label, label)} | {row['total']} | {row['usable']} "
            f"| {row['locations']} | {row['minutes']} |"
        )
    lines += ["", "## Dışarıda bırakılan kayıtlar", ""]
    if report["exclusions"]:
        lines += ["| Neden | Açıklama | Kayıt |", "|---|---|---:|"]
        lines += [f"| `{k}` | {EXCLUSION_REASONS_TR.get(k, k)} | {v} |" for k, v in report["exclusions"].items()]
    else:
        lines.append("Yok.")

    classes = list(report["per_class"])
    lines += [
        "",
        "## Resmî katmanlar (kullanılabilir kayıtlar)",
        "",
        "Her kayıt, dört resmî DCASE katmanından tam olarak birinde test kaydıdır.",
        "",
        "| Katman | " + " | ".join(f"`{c}`" for c in classes) + " |",
        "|---|" + "---:|" * len(classes),
    ]
    for fold, row in report["per_fold"].items():
        lines.append(f"| {fold} | " + " | ".join(str(row.get(c, 0)) for c in classes) + " |")
    lines += ["", "### Resmî katman listelerindeki düzeltmeler", ""]
    if report["fold_fixes"]:
        lines += [
            "Birden fazla katmanda listelenen (`resolved_duplicate`) ya da hiçbir katmanda "
            "olmayan (`resolved_unlisted`) kayıt yerlerinin bütün kayıtlarına tek bir katman "
            "verildi: adaylar arasından kendi sınıfından en az kayıt olan katman.",
            "",
            "| Sınıf | Kayıt yeri | Sorun | Verilen katman | Kayıt |",
            "|---|---|---|---:|---:|",
        ]
        lines += [
            f"| `{f['label']}` | {f['group_id']} | {f['fold_source']} | {f['fold']} | {f['clips']} |"
            for f in report["fold_fixes"]
        ]
    else:
        lines.append("Gerek olmadı.")
    lines += [
        "",
        "## Sızıntı kontrolü",
        "",
        f"- Birden fazla katmanda görünen kayıt yeri: "
        f"**{report['locations_in_several_folds']}** (0 olmalı)",
        f"- Resmî katmanı olmayan kullanılabilir kayıt: {report['unknown_fold']}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    report = dataset_report()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(format_report(report), encoding="utf-8")
    print(f"{report['n_usable']}/{report['n_total']} kullanılabilir kayıt -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
