# Technical documentation: audio processing, data and forensics

Owner: Person 1 (Audio Processing & System Architecture).
Covers `soundscape.data`, `soundscape.audio`, `soundscape.forensics`,
`soundscape.engine` and the Docker image.

## 1. Data pipeline

```
Zenodo 400515 ──download──► data/raw/TUT-acoustic-scenes-2017-development/
               ──organize──► data/processed/<label>/*.wav + data/manifest.csv
               ──validate──► docs/dataset_report.md
               ──features_table──► data/features/features.npz  (hand-off to Person 2)
```

```powershell
python -m soundscape.data.download         # ~3.6 GB, resumable
python -m soundscape.data.organize
python -m soundscape.data.validate
python -m soundscape.data.features_table
```

### Download (`data/download.py`)

The development set is published as ten 1.07 GB zips that mix all 15 scenes.
Instead of downloading 10.7 GB, the downloader:

1. reads `meta.txt` to list the 1560 clips of our five classes;
2. reads only the **central directory** at the end of each remote zip
   (HTTP range request), which gives every member's byte offset;
3. downloads only the byte ranges of wanted members, merging neighbours into
   one request, over 4 parallel connections (Zenodo limits a single
   connection to about 0.25 MB/s; 4 connections reached about 1.6 MB/s);
4. decompresses each member and checks its size and **CRC-32** against the
   zip directory before writing it.

Metadata zips are checked against the MD5 that Zenodo publishes. Member
paths inside zips are never trusted: only the file name is used, and
`safe_extract` refuses entries that would escape the target folder. A run
log is written to `data/raw/download_log.json`. Re-running resumes.

### Organisation and cleaning (`data/organize.py`)

For each clip of our classes, in this order:

| Check | Status in manifest |
|---|---|
| file listed in `meta.txt` but absent | `missing` |
| same SHA-256 as an earlier clip | `duplicate_of:<file>` |
| listed in the authors' `error.txt` (recording errors) | `annotated_error` |
| cannot be decoded, < 1 s, silent, NaN/Inf | `invalid: <reason>` |
| otherwise | `ok`, converted |

Usable clips are converted to **mono, 22 050 Hz, 16-bit PCM WAV**.
Loudness is deliberately **not normalised**: absolute level is part of a
scene (metro vs office). Every row keeps the SHA-256 of both the original
and the converted file, so any copy of the dataset can be verified.

`group_id` is the recording location and `fold` the official DCASE fold
(1-4) in which the clip is a test clip. Clips from one location are cut from
one long recording, so **splits must keep a location on one side**; the
validator checks that no location spans two folds.

## 2. Audio processing

| Step | Function | Notes |
|---|---|---|
| Load | `audio.preprocess.load_audio` | mono float32, resampled to 22 050 Hz (`sr=None` keeps native) |
| Reject | `audio.preprocess.check_audio` | empty, < 1 s, silent (peak < 1e-4), NaN/Inf |
| Windowing | `audio.preprocess.split_into_clips` | 10 s windows; trailing part kept if ≥ 5 s |
| FFT | `audio.spectral.fft_spectrum` | Hann window, amplitude in dBFS |
| STFT | `audio.spectral.stft` | NumPy implementation (frame, window, FFT); equals `librosa.stft(center=False)` in tests |
| Spectrogram | `audio.spectral.stft_spectrogram` | dB relative to max, with Hz and s axes |
| PSD | `audio.spectral.welch_psd` | Welch average, steadier than one FFT |
| Mel | `audio.features.log_mel_spectrogram` | 128 Mel bands, dB |
| MFCC | `audio.features.mfcc` | 40 coefficients |
| Model input | `audio.features.extract_features` | 264-dim vector, see below |

### Feature vector (`FEATURE_VERSION = "v1"`, 264 values)

132 frame-level descriptors, each summarised by its **mean** and
**standard deviation** over time (n_fft 2048, hop 512):

- 40 MFCC, 40 Δ-MFCC, 40 ΔΔ-MFCC
- spectral centroid, bandwidth, roll-off, zero-crossing rate, RMS
- 7 spectral-contrast bands

`feature_names()` gives the name of every column. Any change to
`extract_features` must bump `FEATURE_VERSION`; older models and feature
tables are then refused instead of silently mismatching.

## 3. Forensics

All checks are **indications, not proof**; messages say "olabilir".

| Check | Function | Finding |
|---|---|---|
| SHA-256 of original bytes, before any processing | `forensics.integrity.sha256_file` | identity of the analysed file |
| Byte-identical files | `forensics.integrity.find_duplicates` | dataset cleaning |
| Real format from magic bytes vs extension | `forensics.metadata.detect_container` | `extension_mismatch` |
| WAV header size vs real size | `forensics.metadata.read_riff_chunks` | `riff_size_mismatch` (truncated / appended) |
| Embedded tags (ID3, Vorbis, RIFF INFO) | `read_metadata` | `editing_software` (Audacity, FFmpeg/Lavf, Adobe...) |
| Broadcast WAV `bext` origin | `read_riff_chunks` | `bext_origin` (device, date, time) |
| Sample rate outside standard set | `forensic_findings` | `unusual_sample_rate` |
| Lossy container | `forensic_findings` | `lossy_format` |
| Sharp high-frequency cliff | `audio.spectral.spectral_cutoff` | `spectral_cutoff`: earlier lossy encoding or upsampling |

Signal quality (`audio.quality`) is measured at the **native** sample rate:
peak / RMS level, crest factor, DC offset, clipping ratio and share of
silent 50 ms frames, with flags `clipping`, `mostly_silent`, `very_quiet`,
`dc_offset`.

Thresholds were calibrated on 253 downloaded originals. Median RMS level:
city centre -37 dBFS, metro station -44, home -50, forest -61, office
-62; the quietest clip is -71.5 dBFS and no 50 ms frame goes below
-80 dBFS. "Silent" therefore means below -80 dBFS and "very quiet" an
overall level below -75 dBFS. A first version used -60 / -50 dBFS and
flagged over half of the real clips, which is why calibration matters.

Level is itself a strong cue for the scene, which is why loudness is not
normalised. Phones with automatic gain control raise quiet scenes, so user
recordings may be louder than the training data: a known source of domain
shift for Person 2 to evaluate.

On 273 downloaded originals the engine raised **no** forensic findings, no
spectral cliff and, with the calibrated thresholds, no quality flags, as
expected for clean lossless 24-bit recordings.

## 4. Analysis engine

`soundscape.engine.analyze_file(path)` runs everything in a fixed order and
returns an `AnalysisResult`:

| Field | Content |
|---|---|
| `sha256` | hash of the file as received |
| `metadata` | `read_metadata` output, incl. `riff` for WAV |
| `signal`, `quality_flags` | native-rate level and defects |
| `spectral` | dominant frequencies, band-energy shares, cutoff |
| `forensic_findings` | list of `{code, severity, message}` |
| `prediction` | `models.predict` contract, or `None` |
| `y`, `sr` | mono 22 050 Hz signal for plots (not in JSON) |

`result.to_json()` gives the report data for the PDF. Command line:

```powershell
python -m soundscape.engine kayit.wav --out rapor.json
```

For uploads, pass `original_name=` and `include_filesystem=False` (the temp
copy's timestamps are meaningless).

## 5. Tests

`pytest` runs without the dataset: audio is synthesised, the download is
tested against an in-memory zip served by a fake HTTP function, and the
data pipeline runs on a miniature fake TUT folder covering every exclusion
reason.

## 6. Docker

The `Dockerfile` builds one image for the app, the engine and the tests, on
`python:3.12-slim` (the Python version used in CI).

| Choice | Reason |
|---|---|
| dependencies installed before the code is copied | a code change reuses the dependency layer |
| no system packages | the `soundfile` wheel brings libsndfile with WAV, FLAC, Ogg and MP3 support |
| code on `PYTHONPATH=/app/src`, not pip-installed | `config.py` finds `models/` from its own location; an installed copy would look inside site-packages |
| unprivileged user `soundscape` (uid 1000) | uploads are untrusted input; the code is read-only to the process |
| caches in `/tmp` (`NUMBA_CACHE_DIR`, `MPLCONFIGDIR`) | librosa's numba cache cannot write to site-packages |
| `.dockerignore` excludes `data/`, `docs/`, `.git/`, `.venv/` | the build context is a few MB instead of about 4 GB |
| `HEALTHCHECK` on `/_stcore/health` | Docker reports when the app stops answering |

`models/` is copied as it is at build time, so an image built before
training runs in demo mode. Mount the folder (`-v ...:/app/models:ro`) to
swap the model without rebuilding. On a Linux host, add
`--user "$(id -u):$(id -g)"` when the engine writes into a mounted folder.

The `docker` workflow builds the image on every pull request and on `main`,
runs `pytest` inside it, checks the audio formats libsndfile supports,
analyses a generated file with the engine command line and waits until the
app answers on port 8501.
