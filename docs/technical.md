# Technical documentation: audio processing, data and forensics

Owner: Person 1 (Audio Processing & System Architecture).
Covers `soundscape.data`, `soundscape.audio`, `soundscape.forensics` and
`soundscape.engine`.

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

The official fold lists contain two errors, both in `home`: location b031
(24 clips) is listed in folds 3 **and** 4, and location a036 (18 clips) in
no fold. `assign_folds` gives each such location a single fold for all its
clips (the candidate fold with the fewest clips of the class), and the
manifest's `fold_source` column records it. After the fix every class has
65-81 clips per fold and no location crosses folds.

Result on the real download: **1521 of 1560 clips usable**. The 39
exclusions are all clips the authors annotated as containing recording
errors (24 forest, 15 metro); there were no duplicates, undecodable,
silent or missing clips. See [dataset_report.md](dataset_report.md).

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

## 6. Application and PDF report

Owner: Person 3. `app/streamlit_app.py` only arranges the page; the work is
in `src/`, where it is tested:

| Piece | Module | Notes |
|---|---|---|
| Analysis of an upload or a recording | `engine.analyze_bytes` | temporary file with the original extension, deleted afterwards; no file-system timestamps |
| Wording | `report.presentation` | every Turkish label, notice and number format, shared by the screen and the PDF |
| Charts | `report.plots` | the same reduced data drawn by Plotly (app) and Matplotlib (PDF) |
| PDF | `report.pdf_report` | fpdf2 with DejaVu Sans from matplotlib's data folder, so Turkish letters print |
| Model status | `models.predict.model_info` | demo or trained, plus the bundle's short extras |
| Look | `ui.style`, `ui.components` | the stylesheet and the HTML blocks: header, result card, findings, SHA-256 card |

Each scene has its own colour (`presentation.SCENE_THEME`), used on the
result card, the leading bar of the probability chart and the PDF; all other
marks use one blue, and text is never coloured by scene. The app's HTML is
built from escaped strings, since file names and tags come from the file.
The few rules that touch Streamlit's own widgets (tabs, radio, uploader)
select them by `data-testid`; if a Streamlit release renames one, only that
touch is lost. The uploader's English text is replaced by Turkish through
CSS, because Streamlit offers no setting for it.

The PDF repeats the app's look: a cover band, the result card with a
confidence ring, callouts for notices and findings, striped tables and the
three signal charts on one page.

Long recordings are reduced before drawing: the waveform keeps the minimum
and maximum of at most 2000 buckets, so peaks survive, and spectrogram and
MFCC columns are averaged down to at most 1200. A 10-minute file otherwise
has 13 million samples and 26 000 frames. The spectrogram's colour scale starts at its
5th percentile and the MFCC scale leaves out coefficient 1, which is several
times larger than the rest; otherwise both maps would be almost one colour.

The app caches the analysis by file content and model version (the model
file's modification time), so a newly saved model is used at once.
Microphone recordings are requested at 44 100 Hz, the rate of the training
recordings.

`tests/test_app.py` runs the real script headless with Streamlit's
`AppTest`: it picks the example signal, analyses it and checks the summary,
the SHA-256, the five tabs and both downloads. The usage guide for end users
is [kullanim_kilavuzu.md](kullanim_kilavuzu.md).
