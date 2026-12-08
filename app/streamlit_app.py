"""SoundScape AI: Streamlit user interface (owner: Person 3).

Run:  streamlit run app/streamlit_app.py

Working now: upload -> play -> integrity + metadata -> scene prediction.

TODO(Person 3):
- [ ] Waveform plot (Plotly; downsample first, 10 s is ~220k samples)
- [ ] Spectrogram and MFCC plots (soundscape.audio.features.log_mel_spectrogram / mfcc)
- [ ] Per-window timeline from result["clip_probabilities"]
- [ ] Microphone recording with st.audio_input
- [ ] PDF download (soundscape.report.pdf_report)
- [ ] Visual design and overall user experience
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from soundscape.audio.preprocess import AudioError, load_audio  # noqa: E402
from soundscape.config import CLASS_NAMES_TR, SUPPORTED_EXTENSIONS  # noqa: E402
from soundscape.forensics.integrity import sha256_bytes  # noqa: E402
from soundscape.forensics.metadata import read_metadata  # noqa: E402
from soundscape.models.predict import get_model, predict_signal  # noqa: E402


@st.cache_data(show_spinner=False, max_entries=8)
def load_upload(data: bytes, file_name: str) -> dict:
    """Hash the original bytes, then load audio and metadata from a temp copy."""
    digest = sha256_bytes(data)  # before any processing
    with tempfile.NamedTemporaryFile(suffix=Path(file_name).suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        y, sr = load_audio(tmp_path)  # raises AudioError for unusable files
        meta = read_metadata(tmp_path, include_filesystem=False)
    finally:
        tmp_path.unlink(missing_ok=True)
    meta["file_name"] = file_name
    return {"y": y, "sr": sr, "meta": meta, "sha256": digest}


st.set_page_config(page_title="SoundScape AI", page_icon="🎧", layout="wide")
st.title("🎧 SoundScape AI")
st.caption(
    "Ses kaydının alındığı ortam türünü tahmin eder. "
    "Kesin coğrafi konum veya adres tespiti yapmaz."
)

_, _, is_demo = get_model()
with st.sidebar:
    st.header("Model durumu")
    if is_demo:
        st.warning("Eğitilmiş model yok: demo modu.")
    else:
        st.success("Eğitilmiş model yüklendi.")
    st.caption("Desteklenen formatlar: " + ", ".join(SUPPORTED_EXTENSIONS))

uploaded = st.file_uploader("Ses dosyası yükleyin", type=list(SUPPORTED_EXTENSIONS))
if uploaded is None:
    st.info("Başlamak için bir ses dosyası yükleyin.")
    st.stop()

data = uploaded.getvalue()
st.audio(data)

try:
    with st.spinner("Ses dosyası okunuyor..."):
        loaded = load_upload(data, uploaded.name)
except AudioError as exc:
    st.error(f"Bu dosya analiz edilemiyor: {exc}")
    st.stop()

with st.spinner("Ortam tahmin ediliyor..."):
    result = predict_signal(loaded["y"], loaded["sr"])

st.subheader("Ortam tahmini")
if result["is_demo"]:
    st.warning(
        "DEMO MODU: models/best_model.joblib henüz yok. "
        "Aşağıdaki sonuçlar rastgeledir, gerçek bir tahmin değildir."
    )

col1, col2, col3 = st.columns(3)
col1.metric("Tahmin edilen ortam", CLASS_NAMES_TR.get(result["label"], result["label"]))
col2.metric("Güven", f"%{result['confidence'] * 100:.0f}")
col3.metric("Analiz süresi", f"{result['elapsed_seconds']:.2f} sn")

if result["uncertain"]:
    st.warning("Model bu kayıt için emin değil. Sonucu dikkatli yorumlayın.")

probs = (
    pd.DataFrame(
        {
            "Ortam": [CLASS_NAMES_TR.get(k, k) for k in result["probabilities"]],
            "Olasılık": list(result["probabilities"].values()),
        }
    )
    .sort_values("Olasılık", ascending=False)
    .set_index("Ortam")
)
st.bar_chart(probs)
st.caption(f"{result['n_clips']} adet 10 saniyelik pencere analiz edildi.")

st.subheader("Dosya bütünlüğü ve metadata")
st.text_input("SHA-256", loaded["sha256"], disabled=True)
meta = {k: v for k, v in loaded["meta"].items() if k != "tags"}
st.table(pd.DataFrame({"Alan": list(meta), "Değer": [str(v) for v in meta.values()]}))
if loaded["meta"].get("tags"):
    st.json(loaded["meta"]["tags"])
