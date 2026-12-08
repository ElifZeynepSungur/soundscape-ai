# SoundScape AI

AI-based acoustic scene classification with audio-forensics features.
Given an audio recording, SoundScape AI estimates the **type of environment**
it was recorded in:

| Class | Label |
|---|---|
| City centre / street | `city_center` |
| Forest / nature | `forest_path` |
| Office | `office` |
| Home | `home` |
| Metro station | `metro_station` |

> SoundScape AI estimates an environment *type*. It does not determine a
> geographic location or an address.

**Status:** the data pipeline, audio processing, forensics and the analysis
engine are implemented and tested (see [docs/technical.md](docs/technical.md)).
Model training, the full interface and the PDF report are open tasks. Until
a model is trained the app runs in **demo mode** with meaningless scores.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                                 # all tests use synthetic audio
streamlit run app/streamlit_app.py
```

Python 3.12 is used in CI. The optional CNN needs `pip install torch`.

## Docker

Only [Docker](https://docs.docker.com/get-docker/) is needed (Docker
Desktop on Windows and macOS), no Python setup:

```powershell
docker build -t soundscape-ai .
docker run --rm -p 8501:8501 soundscape-ai          # app on http://localhost:8501
docker run --rm soundscape-ai pytest                # tests inside the image
```

Analyse one file with the command-line engine (the current folder is
mounted at `/work`):

```powershell
docker run --rm -v "${PWD}:/work" soundscape-ai python -m soundscape.engine /work/kayit.wav --out /work/rapor.json
```

The image holds the code and `models/` as they were at build time, never the
dataset. To use a newly trained model without rebuilding, mount the folder:

```powershell
docker run --rm -p 8501:8501 -v "${PWD}/models:/app/models:ro" soundscape-ai
```

## Pipeline

```
Zenodo ──download──► data/raw/ ──organize──► data/processed/ + data/manifest.csv
       ──validate──► docs/dataset_report.md
       ──features_table──► data/features/features.npz
       ──train──► models/best_model.joblib ──► app/streamlit_app.py
```

```powershell
pip install -e .                            # once, makes `soundscape` importable
python -m soundscape.data.download          # Person 1: ~3.6 GB, resumable
python -m soundscape.data.organize          # Person 1
python -m soundscape.data.validate          # Person 1
python -m soundscape.data.features_table    # Person 1
python -m soundscape.models.train           # Person 2
python -m soundscape.engine kayit.wav       # full analysis of one file as JSON
```

## Dataset

**TUT Acoustic Scenes 2017, Development dataset** (DCASE 2017 Task 1,
[Zenodo 400515](https://doi.org/10.5281/zenodo.400515)): 15 scenes,
312 ten-second clips each, 24-bit stereo 44.1 kHz. All five of our classes
are included. Licence: non-commercial use only.

- The downloader fetches only our five classes (1560 clips, ~3.6 GB instead
  of 10.7 GB) by reading the remote zips with HTTP range requests, and
  verifies every clip's CRC-32.
- Duplicates, clips the authors annotated as containing recording errors and
  undecodable / silent clips are excluded. Clean clips become mono 22.05 kHz
  16-bit WAV. Details and counts: [docs/dataset_report.md](docs/dataset_report.md).
- **Split by recording location, never randomly.** Clips are cut from longer
  recordings; a random split puts parts of one recording in both training and
  test sets and reports a falsely high accuracy. Use the manifest's
  `group_id` or the official `fold` column.
- The data itself is never committed to this repository.

The recordings were made in Finland. Expect lower accuracy on your own phone
recordings. Measuring that gap is part of the evaluation.

## Project structure

```
soundscape-ai/
├── app/streamlit_app.py        # user interface
├── src/soundscape/
│   ├── config.py               # shared constants: sample rate, classes, thresholds
│   ├── engine.py               # one call = full analysis of a file
│   ├── audio/                  # preprocess, features, spectral (FFT/STFT), quality
│   ├── forensics/              # integrity (SHA-256), metadata + forensic findings
│   ├── data/                   # download, organize, validate, features_table
│   ├── models/                 # train.py, evaluate.py, predict.py
│   └── report/                 # pdf_report.py
├── docs/                       # technical documentation, dataset report
├── tests/                      # pytest, synthetic audio only
├── data/                       # raw/ processed/ features/ (git-ignored)
├── models/                     # trained model (git-ignored)
├── notebooks/                  # exploration
├── Dockerfile                  # one image: app, engine and tests
└── .github/workflows/
    ├── tests.yml               # CI: pytest on every push and PR
    └── docker.yml              # CI: build the image, test it, start the app
```

## Module contracts

These signatures let the three parts be built in parallel. Change them only
as a team.

| Function | Module | Returns |
|---|---|---|
| `load_audio(path)` | `audio.preprocess` | `(y, sr)`: mono float32 at 22 050 Hz, or raises `AudioError` |
| `split_into_clips(y, sr)` | `audio.preprocess` | list of 10 s windows |
| `extract_features(y, sr)` | `audio.features` | vector of size `FEATURE_DIM`; the only training/app input |
| `sha256_file(path)` / `sha256_bytes(data)` | `forensics.integrity` | hex digest |
| `read_metadata(path)` | `forensics.metadata` | dict of technical properties, tags, WAV chunks |
| `forensic_findings(meta, cutoff_hz)` | `forensics.metadata` | list of `{code, severity, message}` |
| `stft_spectrogram(y, sr)` / `fft_spectrum(y, sr)` | `audio.spectral` | axes + dB matrix / spectrum for plots |
| `analyze_file(path)` | `engine` | `AnalysisResult`: everything above + prediction, `to_json()` |
| `save_feature_table` / `load_feature_table` | `data.features_table` | `features.npz` with X, y, groups, folds, paths |
| `save_model_bundle(pipeline)` | `models.predict` | `models/best_model.joblib` |
| `predict(path)` / `predict_signal(y, sr)` | `models.predict` | `label`, `confidence`, `probabilities`, `uncertain`, `is_demo`, ... |

Changing `extract_features` requires bumping `FEATURE_VERSION`; models
trained on older features then refuse to load.

## Team

| Role | Member | Owns |
|---|---|---|
| Audio Processing & System Architecture | Person 1 | `audio/`, `forensics/`, `data/`, tests, CI |
| Machine Learning Engineering | Person 2 | `models/` |
| Application Development & Integration | Person 3 | `app/`, `report/` |

Open tasks are marked `TODO(Person N)` in the code.

## Workflow

1. Never push to `main` directly. Create a branch: `feature/<topic>`.
2. Open a pull request; another member reviews and merges it.
3. CI must be green before merging.

## Roadmap

**Phase 1: core**
- [x] Environment, structure, shared contracts
- [x] Dataset download, cleaning and organisation
- [x] Preprocessing, FFT/STFT, MFCC and Log-Mel features
- [ ] Random Forest and SVM
- [x] Basic interface and prediction (demo mode)

**Phase 2: professional**
- [ ] Waveform, spectrogram and MFCC plots in the app
- [x] Metadata analysis, forensic findings and SHA-256 integrity
- [x] Modular analysis engine
- [ ] Model comparison and error analysis
- [x] Low-confidence warning (thresholds to tune)
- [x] Automated tests
- [x] English README

**Phase 3: if time allows**
- [ ] CNN on log-Mel spectrograms
- [ ] Microphone recording
- [ ] PDF analysis report
- [x] Docker
- [ ] Online demo (Streamlit Community Cloud)

## Limitations

- Five classes only; anything else is forced into one of them, so check the
  low-confidence warning.
- Uploaded files are written to a temporary file for decoding and deleted
  immediately.
