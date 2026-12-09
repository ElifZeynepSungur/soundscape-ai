"""İndirilen TUT Acoustic Scenes 2017 kayıtlarını temiz bir veri setine dönüştürme (sorumlu: 1. kişi).

Çalıştırma:  python -m soundscape.data.organize      (soundscape.data.download'dan sonra)

Beş sınıfımızın her kaydı için:

1. özgün dosyanın SHA-256 özeti alınır (kaynağı belgelemek için),
2. bayt bayt aynı olan kopyalar atılır,
3. veri setini hazırlayanların kayıt hatası içerdiğini işaretlediği kayıtlar
   atılır (error.txt),
4. kaydın açılabildiği, çok kısa, sessiz ya da bozuk olmadığı kontrol edilir,
5. kayıt tek kanallı, ``SAMPLE_RATE`` Hz, 16 bit WAV olarak
   data/processed/<etiket>/ klasörüne yazılır. Ses seviyesi eşitlenMEZ:
   seviye ortamın bir parçasıdır (metro ofisten daha gürültülüdür),
6. data/manifest.csv yazılır.

``group_id``, meta.txt'deki kayıt yeridir. ``fold``, kaydın test kaydı olarak
yer aldığı resmî DCASE çapraz doğrulama katmanıdır (1-4); bir kayıt yeri asla
iki katmana bölünmez. 2. kişi veriyi bunlardan birine göre ayırmalı, asla
rastgele ayırmamalı.

Resmî düzende iki hata var, ikisi de ``home`` sınıfında: b031 kayıt yeri hem
3. hem 4. katmanda listelenmiş, a036 ise hiçbir katmanda yok.
``assign_folds`` böyle her kayıt yerine, bütün kayıtları için tek bir katman
verir ve bunu ``fold_source`` sütununa yazar.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from soundscape.audio.preprocess import AudioError, load_audio
from soundscape.config import CLASSES, MANIFEST_PATH, PROCESSED_DIR, PROJECT_ROOT, TUT_DIR
from soundscape.forensics.integrity import sha256_file

MANIFEST_COLUMNS = [
    "path",  # işlenmiş kayıt, proje klasörüne göre yolu
    "label",
    "group_id",  # kayıt yeri
    "fold",  # resmî test katmanı 1-4 (0 = bilinmiyor)
    "fold_source",  # katmanın nereden geldiği: official / location / resolved_duplicate / resolved_unlisted
    "duration",
    "sha256",  # işlenmiş kaydın özeti
    "source_file",  # meta.txt'de yazdığı gibi
    "source_sha256",  # indirilen özgün dosyanın özeti
    "error_seconds",  # özgün kayıtta işaretlenmiş hatalı saniyeler
    "status",  # "ok" ya da kaydın neden dışarıda bırakıldığı
]


# --- Veri setinin bilgi dosyaları --------------------------------------------------
def read_meta(meta_path: str | Path) -> pd.DataFrame:
    """meta.txt -> ``file``, ``label``, ``group_id`` sütunları."""
    df = pd.read_csv(meta_path, sep="\t", header=None, names=["file", "label", "group_id"], dtype=str)
    return df.apply(lambda col: col.str.strip())


def read_errors(error_path: str | Path) -> pd.Series:
    """error.txt -> her dosya için kayıt hatası olarak işaretlenmiş saniye."""
    df = pd.read_csv(error_path, sep="\t", header=None, names=["file", "start", "end", "kind"])
    df["file"] = df["file"].str.strip()
    df["seconds"] = df["end"].astype(float) - df["start"].astype(float)
    return df.groupby("file")["seconds"].sum()


def read_folds(setup_dir: str | Path) -> pd.Series:
    """evaluation_setup/ -> her dosyanın test kaydı olarak yer aldığı resmî katman numarası."""
    parts = []
    for path in sorted(Path(setup_dir).glob("fold*_evaluate.txt")):
        match = re.fullmatch(r"fold(\d+)_evaluate\.txt", path.name)
        if not match:
            continue
        df = pd.read_csv(path, sep="\t", header=None, usecols=[0], names=["file"], dtype=str)
        parts.append(df.assign(fold=int(match.group(1))))
    if not parts:
        return pd.Series(dtype=int)
    folds = pd.concat(parts)
    folds["file"] = folds["file"].str.strip()
    return folds.set_index("file")["fold"]  # bir dosya birden fazla kez görünebilir


def assign_folds(meta: pd.DataFrame, folds: pd.Series) -> pd.DataFrame:
    """Her kayda tam olarak bir katman verir; her kayıt yeri tek bir katmanda kalır.

    ``fold_source`` katmanın nereden geldiğini söyler:
    - ``official``: tam olarak bir katmanda listelenmiş;
    - ``location``: kendi başına kullanılamıyor ama aynı yerdeki diğer
      kayıtlar aynı katmanda;
    - ``resolved_duplicate``: kayıt yeri birden fazla katmanda listelenmiş;
      aday katmanlardan, o ana kadar kendi sınıfından en az kayıt olanı verilir;
    - ``resolved_unlisted``: kayıt yeri hiçbir katmanda yok; o ana kadar kendi
      sınıfından en az kayıt olan katman verilir.
    """
    listed = folds.groupby(level=0).agg(lambda s: sorted(set(s)))
    out = meta[["file", "label", "group_id"]].copy()
    out["candidates"] = out["file"].map(listed)
    out["fold"] = out["candidates"].map(lambda c: c[0] if isinstance(c, list) and len(c) == 1 else 0)
    out["fold_source"] = np.where(out["fold"] > 0, "official", "")
    all_folds = sorted(set(folds.tolist())) or [1]

    pending = list(out[out["fold"] == 0].groupby("group_id"))
    # önce bir yerde listelenmiş (seçeneği kısıtlı) kayıt yerleri, sonra serbest olanlar
    pending.sort(key=lambda item: (not item[1]["candidates"].map(lambda c: isinstance(c, list)).any(), item[0]))
    for gid, grp in pending:
        known = set(out.loc[(out["group_id"] == gid) & (out["fold"] > 0), "fold"])
        if len(known) == 1:
            choice, source = known.pop(), "location"
        else:
            listed_somewhere = [c for c in grp["candidates"] if isinstance(c, list)]
            candidates = sorted({f for c in listed_somewhere for f in c}) or all_folds
            same_class = out[(out["label"] == grp["label"].iloc[0]) & (out["fold"] > 0)]
            counts = same_class.groupby("fold").size()
            choice = min(candidates, key=lambda f: (counts.get(f, 0), f))
            source = "resolved_duplicate" if listed_somewhere else "resolved_unlisted"
        out.loc[grp.index, "fold"] = choice
        out.loc[grp.index, "fold_source"] = source
    return out[["file", "fold", "fold_source"]]


# --- Dosya yolları -----------------------------------------------------------------
def to_manifest_path(path: Path) -> str:
    """Mümkünse proje klasörüne göre POSIX yolu; böylece manifest başka bilgisayarda da çalışır."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def from_manifest_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --- Dönüştürme ---------------------------------------------------------------------
def convert_file(src: str | Path, dst: str | Path) -> float:
    """``src`` dosyasını ``dst`` konumuna tek kanallı, SAMPLE_RATE Hz, PCM_16 WAV olarak yazar; süresini döndürür."""
    y, sr = load_audio(src)  # kullanılamayan dosyalarda AudioError fırlatır
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y, sr, subtype="PCM_16")
    return len(y) / sr


def build_manifest(
    tut_dir: Path = TUT_DIR,
    out_dir: Path = PROCESSED_DIR,
    manifest_path: Path = MANIFEST_PATH,
    classes: list[str] = CLASSES,
    max_error_seconds: float = 0.0,
) -> pd.DataFrame:
    """Modül açıklamasındaki 1-6. adımlar. Manifest tablosunu döndürür."""
    tut_dir, out_dir = Path(tut_dir), Path(out_dir)
    meta = read_meta(tut_dir / "meta.txt")
    meta = meta[meta["label"].isin(classes)].reset_index(drop=True)
    errors = read_errors(tut_dir / "error.txt") if (tut_dir / "error.txt").exists() else pd.Series(dtype=float)
    folds = assign_folds(meta, read_folds(tut_dir / "evaluation_setup")).set_index("file")
    resolved = folds[~folds["fold_source"].isin(["official", "location"])]
    if not resolved.empty:
        print(f"  resmî katman listesi {len(resolved)} kayıt için düzeltildi", flush=True)

    first_seen: dict[str, str] = {}
    rows = []
    for i, r in enumerate(meta.itertuples(index=False), 1):
        row = {
            "path": "",
            "label": r.label,
            "group_id": r.group_id,
            "fold": int(folds.at[r.file, "fold"]),
            "fold_source": folds.at[r.file, "fold_source"],
            "duration": np.nan,
            "sha256": "",
            "source_file": r.file,
            "source_sha256": "",
            "error_seconds": round(float(errors.get(r.file, 0.0)), 3),
            "status": "ok",
        }
        rows.append(row)
        src = tut_dir / r.file
        if not src.exists():
            row["status"] = "missing"
            continue
        row["source_sha256"] = digest = sha256_file(src)
        if digest in first_seen:
            row["status"] = f"duplicate_of:{first_seen[digest]}"
            continue
        first_seen[digest] = r.file
        if row["error_seconds"] > max_error_seconds:
            row["status"] = "annotated_error"
            continue
        dst = out_dir / r.label / Path(r.file).name
        try:
            duration = convert_file(src, dst)
        except AudioError as exc:
            row["status"] = f"invalid: {exc}"
            continue
        row.update(path=to_manifest_path(dst), duration=round(duration, 3), sha256=sha256_file(dst))
        if i % 200 == 0 or i == len(meta):
            print(f"  {i}/{len(meta)} kayıt işlendi", flush=True)

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    ok = int((manifest["status"] == "ok").sum())
    print(f"manifest: {ok}/{len(manifest)} kayıt kullanılabilir -> {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    build_manifest()
