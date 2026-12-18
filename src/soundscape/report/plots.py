"""Analiz grafikleri: uygulama için Plotly, PDF rapor için Matplotlib (PNG).

Sorumlu: 3. kişi. Veri yardımcıları uzun sinyalleri ekranın gösterebileceği
boyuta indirir (10 dakikalık bir dosyada 13 milyon örnek ve 26 000
spektrogram çerçevesi vardır); iki çizim yöntemi de aynı küçültülmüş veriyi
aynı renklerle çizer.

Renkler: tek seriden oluşan grafiklerde tek bir mavi; pencere olasılıklarında
açıktan koyuya tek renkli mavi ölçek; spektrogramda ses programlarında
alışılmış "magma" ölçeği (koyudan parlağa, algıda eşit adımlı ve renk körlüğüne
uygun); artı/eksi değerlerde (MFCC) mavi-gri-kırmızı ikili ölçek. Zemin beyaz,
eksenler gri.
"""

from __future__ import annotations

import io
from typing import Any

import librosa
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plotly.colors import sequential

from soundscape.audio.features import N_MELS, log_mel_spectrogram, mfcc
from soundscape.audio.spectral import HOP_LENGTH
from soundscape.report.presentation import (
    BAND_NAMES_TR,
    CLASS_ICONS,
    fmt_percent,
    scene_name,
    scene_theme,
    window_label,
)

MAX_POINTS = 2000  # ekrandaki dalga formu aralığı sayısı
MAX_FRAMES = 1200  # ekrandaki spektrogram / MFCC sütun sayısı

# --- Renk paleti ---------------------------------------------------------------------
BLUE = "#257de0"
BLUE_LIGHT = "#b6d5f8"
MUTED = "#d5dde8"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQUENTIAL = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = ["#0e3d7e", "#338ced", "#b6d5f8", "#efefef", "#f6b3b3", "#ec4647", "#a12324"]
SPECTRO_SCALE = "magma"  # Matplotlib (PDF)
# Plotly'de aynı ölçek. İlk rengi (#000004) bir tık açık: Streamlit #000001 gibi renkleri kendi
# temasının yer tutucusu sayıp değiştiriyor, en sessiz yerler pembe görünüyordu.
SPECTRO_COLORS = ["#03030a", *sequential.Magma[1:]]
# Dalga formu dolgusu: ortada koyu, kenarlara doğru açılan mavi
WAVE_GRADIENT = [[0.0, "rgba(51,140,237,0.22)"], [0.5, "#1757ac"], [1.0, "rgba(51,140,237,0.22)"]]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
HZ_TICKS = [100, 500, 1000, 2000, 4000, 8000]


# --- Veriyi küçültme ----------------------------------------------------------------
def waveform_envelope(
    y: np.ndarray, sr: int, max_points: int = MAX_POINTS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(zamanlar, alt, üst)``: her aralığın en küçük ve en büyük değeri; böylece küçültmede tepeler kaybolmaz."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) <= max_points:
        return np.arange(len(y)) / sr, y, y
    bucket = int(np.ceil(len(y) / max_points))
    padded = np.pad(y, (0, (-len(y)) % bucket), mode="edge")
    blocks = padded.reshape(-1, bucket)
    times = np.minimum((np.arange(len(blocks)) + 0.5) * bucket, len(y) - 1) / sr
    return times, blocks.min(axis=1), blocks.max(axis=1)


def pool_frames(
    S: np.ndarray, times: np.ndarray, max_frames: int = MAX_FRAMES
) -> tuple[np.ndarray, np.ndarray]:
    """En fazla ``max_frames`` sütun kalana kadar komşu sütunların ortalamasını alır."""
    n = S.shape[1]
    if n <= max_frames:
        return S, times
    group = int(np.ceil(n / max_frames))
    pad = (-n) % group
    S_p = np.pad(S, ((0, 0), (0, pad)), mode="edge")
    t_p = np.pad(times, (0, pad), mode="edge")
    S_out = S_p.reshape(S.shape[0], -1, group).mean(axis=2)
    return S_out, t_p.reshape(-1, group).mean(axis=1)


def mel_data(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-Mel spektrogramın ``(zamanlar_sn, bant_merkezi_hz, S_db)`` değerleri, ekrana göre küçültülmüş."""
    S = log_mel_spectrogram(y, sr)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP_LENGTH)
    freqs = librosa.mel_frequencies(n_mels=N_MELS + 2, fmax=sr / 2)[1:-1]
    S, times = pool_frames(S, times)
    return times, freqs, S


def mfcc_data(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """``(zamanlar_sn, M)``, 1..39 numaralı katsayılarla. Genel ses seviyesini taşıyan
    0. katsayı dışarıda bırakılır, çünkü ölçeği diğer bütün satırları soldururdu."""
    M = mfcc(y, sr)[1:]
    times = librosa.frames_to_time(np.arange(M.shape[1]), sr=sr, hop_length=HOP_LENGTH)
    M, times = pool_frames(M, times)
    return times, M


def amplitude_limit(lo: np.ndarray, hi: np.ndarray) -> float:
    """Simetrik y ekseni aralığı: sessiz ortamlar da (ofiste tepe değer 0,01 civarı) görünür kalır."""
    peak = max(float(np.max(np.abs(lo), initial=0)), float(np.max(np.abs(hi), initial=0)))
    return max(peak * 1.1, 1e-3)


def _hz_ticks(freqs: np.ndarray) -> tuple[list[float], list[str]]:
    """Mel ölçekli eksen için yuvarlak frekansların bant sırasındaki konumları."""
    idx = np.arange(len(freqs))
    shown = [hz for hz in HZ_TICKS if freqs[0] <= hz <= freqs[-1]]
    labels = [f"{hz // 1000} kHz" if hz >= 1000 else f"{hz} Hz" for hz in shown]
    return [float(np.interp(hz, freqs, idx)) for hz in shown], labels


def window_matrix(prediction: dict[str, Any], duration: float) -> tuple[list[str], list[str], np.ndarray]:
    """``(ortam adları, pencere etiketleri, olasılıklar[ortam, pencere])``."""
    classes = list(prediction["probabilities"])
    P = np.asarray(prediction["clip_probabilities"], dtype=float).T
    windows = [window_label(i, duration) for i in range(P.shape[1])]
    return [scene_name(c) for c in classes], windows, P


# --- Plotly (uygulama) ---------------------------------------------------------------
def _layout(fig: go.Figure, height: int, **kwargs: Any) -> go.Figure:
    axis = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2),
                title_font=dict(color=INK_2))
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family=FONT, color=INK, size=13),
        hoverlabel=dict(font_family=FONT),
        showlegend=False,
        **kwargs,
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def probability_figure(probabilities: dict[str, float]) -> go.Figure:
    """Yatay çubuklar, en yüksek olasılık en üstte; tahmin edilen ortam kendi renginde."""
    items = sorted(probabilities.items(), key=lambda kv: kv[1])
    top = max(probabilities, key=probabilities.__getitem__)
    fig = go.Figure(go.Bar(
        x=[p for _, p in items],
        y=[f"{CLASS_ICONS.get(c, '')} {scene_name(c)}" for c, _ in items],
        orientation="h",
        marker=dict(color=[scene_theme(c)["accent"] if c == top else MUTED for c, _ in items], cornerradius=6),
        text=[fmt_percent(p) for _, p in items],
        textposition="outside",
        textfont=dict(size=14, color=INK),
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", showgrid=True)
    fig.update_yaxes(tickfont=dict(size=14, color=INK))
    return _layout(fig, height=280, bargap=0.32)


def band_figure(band_energy: dict[str, float]) -> go.Figure:
    """Enerjinin frekans bantlarına dağılımı; düşük bant en üstte."""
    items = list(band_energy.items())[::-1]
    fig = go.Figure(go.Bar(
        x=[v for _, v in items],
        y=[BAND_NAMES_TR.get(k, k) for k, _ in items],
        orientation="h",
        marker=dict(color=BLUE, cornerradius=6),
        text=[fmt_percent(v) for _, v in items],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%", showgrid=True)
    return _layout(fig, height=220, bargap=0.35)


def timeline_figure(prediction: dict[str, Any], duration: float) -> go.Figure:
    """Her 10 saniyelik pencerede her ortamın olasılığı."""
    names, windows, P = window_matrix(prediction, duration)
    fig = go.Figure(go.Heatmap(
        z=P, x=windows, y=names, zmin=0, zmax=1,
        colorscale=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
        xgap=2, ygap=2,
        colorbar=dict(title="Olasılık", tickformat=".0%", thickness=12),
        hovertemplate="%{x}<br>%{y}: %{z:.1%}<extra></extra>",
    ))
    fig.update_xaxes(title="Pencere", showgrid=False)
    fig.update_yaxes(showgrid=False)
    return _layout(fig, height=60 + 42 * len(names))


def waveform_figure(y: np.ndarray, sr: int) -> go.Figure:
    t, lo, hi = waveform_envelope(y, sr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=hi, mode="lines", line=dict(color="rgba(37,125,224,0.55)", width=1),
                             hovertemplate="%{x:.2f} sn<br>tepe %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=lo, mode="lines", line=dict(color="rgba(37,125,224,0.55)", width=1),
                             fill="tonexty", fillcolor="rgba(37,125,224,0.35)",
                             fillgradient=dict(type="vertical", colorscale=WAVE_GRADIENT),
                             hovertemplate="%{x:.2f} sn<br>dip %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="Zaman (sn)")
    limit = amplitude_limit(lo, hi)
    fig.update_yaxes(title="Genlik", range=[-limit, limit])
    return _layout(fig, height=240, hovermode="x unified")


def db_range(S: np.ndarray) -> tuple[float, float]:
    """Spektrogramın renk aralığı: en sessiz %5'lik kısım en koyu rengi paylaşır;
    böylece renk ölçeği sesin asıl bulunduğu aralığa harcanır."""
    return float(np.percentile(S, 5)), float(S.max())


def mfcc_limit(M: np.ndarray) -> float:
    """MFCC haritasının simetrik renk sınırı. 1. katsayı diğerlerinden kat kat
    büyüktür; diğerlerinin kontrastı korunsun diye hesaba katılmaz."""
    rest = M[1:] if M.shape[0] > 1 else M
    return float(np.percentile(np.abs(rest), 99)) or 1.0


def spectrogram_figure(y: np.ndarray, sr: int) -> go.Figure:
    times, freqs, S = mel_data(y, sr)
    tickvals, ticktext = _hz_ticks(freqs)
    fig = go.Figure(go.Heatmap(
        z=S, x=times, y=np.arange(len(freqs)), customdata=np.tile(freqs[:, None], (1, len(times))),
        zmin=db_range(S)[0], zmax=db_range(S)[1],
        colorscale=[[i / (len(SPECTRO_COLORS) - 1), c] for i, c in enumerate(SPECTRO_COLORS)],
        colorbar=dict(title="dB", thickness=12),
        hovertemplate="%{x:.2f} sn<br>%{customdata:.0f} Hz<br>%{z:.0f} dB<extra></extra>",
    ))
    fig.update_xaxes(title="Zaman (sn)", showgrid=False)
    fig.update_yaxes(title="Frekans (Mel ölçeği)", tickvals=tickvals, ticktext=ticktext, showgrid=False)
    return _layout(fig, height=320)


def mfcc_figure(y: np.ndarray, sr: int) -> go.Figure:
    times, M = mfcc_data(y, sr)
    limit = mfcc_limit(M)
    fig = go.Figure(go.Heatmap(
        z=M, x=times, y=np.arange(1, M.shape[0] + 1), zmin=-limit, zmax=limit, zmid=0,
        colorscale=[[i / (len(DIVERGING) - 1), c] for i, c in enumerate(DIVERGING)],
        colorbar=dict(title="Değer", thickness=12),
        hovertemplate="%{x:.2f} sn<br>MFCC %{y}: %{z:.1f}<extra></extra>",
    ))
    fig.update_xaxes(title="Zaman (sn)", showgrid=False)
    fig.update_yaxes(title="MFCC katsayısı", showgrid=False)
    return _layout(fig, height=300)


# --- Matplotlib PNG (PDF rapor) ------------------------------------------------------
_DIV_CMAP = LinearSegmentedColormap.from_list("soundscape_div", DIVERGING)


def _new_axes(width: float, height: float) -> tuple[Figure, Any]:
    fig = Figure(figsize=(width, height), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    return fig, ax


def _png(fig: Figure) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor="white")
    return buf.getvalue()


def probability_png(probabilities: dict[str, float]) -> bytes:
    items = sorted(probabilities.items(), key=lambda kv: kv[1])
    top = max(probabilities, key=probabilities.__getitem__)
    fig, ax = _new_axes(7, 2.4)
    bars = ax.barh([scene_name(c) for c, _ in items], [p for _, p in items], height=0.6,
                   color=[scene_theme(c)["accent"] if c == top else MUTED for c, _ in items])
    for bar, (_, p) in zip(bars, items):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, fmt_percent(p),
                va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(lambda v, _: f"%{v * 100:.0f}")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return _png(fig)


def waveform_png(y: np.ndarray, sr: int) -> bytes:
    t, lo, hi = waveform_envelope(y, sr)
    fig, ax = _new_axes(7, 1.9)
    ax.fill_between(t, lo, hi, color=BLUE, alpha=0.45, linewidth=0)
    ax.plot(t, hi, color=BLUE, linewidth=0.6)
    ax.plot(t, lo, color=BLUE, linewidth=0.6)
    limit = amplitude_limit(lo, hi)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("Zaman (sn)", fontsize=8, color=INK_2)
    ax.set_ylabel("Genlik", fontsize=8, color=INK_2)
    return _png(fig)


def spectrogram_png(y: np.ndarray, sr: int) -> bytes:
    times, freqs, S = mel_data(y, sr)
    tickvals, ticktext = _hz_ticks(freqs)
    fig, ax = _new_axes(7, 2.6)
    extent = (float(times[0]), float(times[-1]) if len(times) > 1 else 1.0, -0.5, len(freqs) - 0.5)
    lo, hi = db_range(S)
    im = ax.imshow(S, origin="lower", aspect="auto", cmap=SPECTRO_SCALE, vmin=lo, vmax=hi, extent=extent,
                   interpolation="nearest")
    ax.set_yticks(tickvals, ticktext)
    ax.set_xlabel("Zaman (sn)", fontsize=8, color=INK_2)
    ax.set_ylabel("Frekans (Mel)", fontsize=8, color=INK_2)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("dB", fontsize=8, color=INK_2)
    cbar.ax.tick_params(labelsize=7, colors=INK_2)
    return _png(fig)


def mfcc_png(y: np.ndarray, sr: int) -> bytes:
    times, M = mfcc_data(y, sr)
    limit = mfcc_limit(M)
    fig, ax = _new_axes(7, 2.4)
    extent = (float(times[0]), float(times[-1]) if len(times) > 1 else 1.0, 0.5, M.shape[0] + 0.5)
    im = ax.imshow(M, origin="lower", aspect="auto", cmap=_DIV_CMAP, vmin=-limit, vmax=limit,
                   extent=extent, interpolation="nearest")
    ax.set_xlabel("Zaman (sn)", fontsize=8, color=INK_2)
    ax.set_ylabel("MFCC katsayısı", fontsize=8, color=INK_2)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.ax.tick_params(labelsize=7, colors=INK_2)
    return _png(fig)
