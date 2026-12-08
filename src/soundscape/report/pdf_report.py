"""PDF analysis report (owner: Person 3).

TODO(Person 3): implement ``build_pdf_report`` with fpdf2.
- Turkish characters (ş, ğ, ı, İ) need a Unicode TTF font: put
  DejaVuSans.ttf in assets/fonts/ and call ``pdf.add_font(...)``. The
  built-in PDF fonts fail on these characters.
- Contents: file name, SHA-256, metadata table, predicted scene and
  confidence, probability chart, waveform / spectrogram images (save the
  matplotlib figures as PNG, then ``pdf.image``), uncertainty warning,
  analysis date and the disclaimer that this is a scene-type estimate,
  not a location.
- Return bytes, so the app can offer
  ``st.download_button(data=..., file_name="soundscape_rapor.pdf")``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any


def build_pdf_report(
    result: dict[str, Any],
    metadata: dict[str, Any],
    sha256: str,
    images: Sequence[str | Path] = (),
) -> bytes:
    raise NotImplementedError("TODO(Person 3)")
