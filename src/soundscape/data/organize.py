"""Turn the downloaded TUT Acoustic Scenes 2017 clips into a clean dataset (owner: Person 1).

Run:  python -m soundscape.data.organize      (after soundscape.data.download)

For every clip of our five classes:

1. hash the original file (SHA-256) for provenance,
2. drop byte-identical duplicates,
3. drop clips the dataset authors annotated as containing recording errors
   (error.txt),
4. check the clip decodes and is not too short, silent or corrupt,
5. convert it to mono ``SAMPLE_RATE`` Hz 16-bit WAV in
   data/processed/<label>/. Loudness is NOT normalised: level is part of the
   scene (a metro is louder than an office),
6. write data/manifest.csv.

``group_id`` is the recording location from meta.txt. ``fold`` is the
official DCASE cross-validation fold (1-4) in which the clip is a test clip;
locations never cross folds. Person 2 must split by one of them, never
randomly.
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
    "path",  # processed clip, relative to the project root
    "label",
    "group_id",  # recording location
    "fold",  # official test fold 1-4 (0 = unknown)
    "duration",
    "sha256",  # of the processed clip
    "source_file",  # as listed in meta.txt
    "source_sha256",  # of the original download
    "error_seconds",  # annotated recording errors in the original
    "status",  # "ok" or the reason the clip is excluded
]


# --- Dataset metadata --------------------------------------------------------------
def read_meta(meta_path: str | Path) -> pd.DataFrame:
    """meta.txt -> columns ``file``, ``label``, ``group_id``."""
    df = pd.read_csv(meta_path, sep="\t", header=None, names=["file", "label", "group_id"], dtype=str)
    return df.apply(lambda col: col.str.strip())


def read_errors(error_path: str | Path) -> pd.Series:
    """error.txt -> seconds annotated as recording error, per file."""
    df = pd.read_csv(error_path, sep="\t", header=None, names=["file", "start", "end", "kind"])
    df["file"] = df["file"].str.strip()
    df["seconds"] = df["end"].astype(float) - df["start"].astype(float)
    return df.groupby("file")["seconds"].sum()


def read_folds(setup_dir: str | Path) -> pd.Series:
    """evaluation_setup/ -> official fold number in which each file is a test clip."""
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
    return folds.set_index("file")["fold"]


# --- Paths -------------------------------------------------------------------------
def to_manifest_path(path: Path) -> str:
    """Project-relative POSIX path when possible, so the manifest is portable."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def from_manifest_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --- Conversion --------------------------------------------------------------------
def convert_file(src: str | Path, dst: str | Path) -> float:
    """Write ``src`` as mono SAMPLE_RATE Hz PCM_16 WAV at ``dst``; return its duration."""
    y, sr = load_audio(src)  # raises AudioError for unusable files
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
    """Steps 1-6 of the module docstring. Returns the manifest."""
    tut_dir, out_dir = Path(tut_dir), Path(out_dir)
    meta = read_meta(tut_dir / "meta.txt")
    meta = meta[meta["label"].isin(classes)].reset_index(drop=True)
    errors = read_errors(tut_dir / "error.txt") if (tut_dir / "error.txt").exists() else pd.Series(dtype=float)
    folds = read_folds(tut_dir / "evaluation_setup")

    first_seen: dict[str, str] = {}
    rows = []
    for i, r in enumerate(meta.itertuples(index=False), 1):
        row = {
            "path": "",
            "label": r.label,
            "group_id": r.group_id,
            "fold": int(folds.get(r.file, 0)),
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
            print(f"  {i}/{len(meta)} clips processed", flush=True)

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    ok = int((manifest["status"] == "ok").sum())
    print(f"manifest: {ok}/{len(manifest)} clips usable -> {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    build_manifest()
