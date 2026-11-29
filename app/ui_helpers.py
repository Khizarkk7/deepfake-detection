"""Streamlit-free helpers for the demo app (kept separate so they can be unit-tested)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

LABEL_STYLE = {
    "FAKE": ("#d62728", "Likely manipulated"),
    "REAL": ("#2ca02c", "Likely authentic"),
    "UNCERTAIN": ("#ff9800", "Not enough evidence to decide"),
}


def media_kind(name: str) -> str | None:
    """'image', 'video' or None from a file name."""
    ext = Path(name).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    return None


def save_upload(data: bytes, name: str, workdir: str | Path | None = None) -> Path:
    """Write uploaded bytes to a real file (Windows cannot reopen an open NamedTemporaryFile)."""
    folder = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="dfd_"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(name).name
    path.write_bytes(data)
    return path


def list_samples(folder: str | Path) -> list[Path]:
    """Images and videos in the demo samples folder, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if media_kind(p.name))


def banner_html(decision: dict) -> str:
    """Coloured verdict box for a Decision.to_dict()."""
    label = decision["label"]
    color, subtitle = LABEL_STYLE.get(label, ("#607d8b", ""))
    conf = decision.get("confidence", 0.0) or 0.0
    return (
        f'<div style="border-left:8px solid {color};padding:12px 16px;border-radius:6px;'
        f'background:{color}14"><div style="font-size:30px;font-weight:700;color:{color}">'
        f"{label}</div><div>{subtitle} &middot; confidence {conf:.0%}</div>"
        f'<div style="opacity:.75;font-size:14px">{decision.get("reason", "")}</div></div>'
    )


def _fmt(value, spec: str, unit: str = "") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:{spec}}{unit}"


def physio_rows(summary: dict | None) -> list[dict]:
    """Table rows (Signal, Value, Note) from PhysioResult.summary()."""
    if not summary:
        return []
    b, p = summary["blink"], summary["pulse"]
    pulse_note = "clear heartbeat peak" if p.get("reliable") else p.get("reason", "")
    return [
        {"Signal": "Face tracked", "Value": _fmt(summary["face_ratio"], ".0%"), "Note": ""},
        {
            "Signal": "Blink rate",
            "Value": _fmt(b["blinks_per_min"], ".1f", " /min"),
            "Note": f"{b['blink_count']} blinks; typical adult at rest ~8-21 /min",
        },
        {
            "Signal": "Pulse (rPPG)",
            "Value": _fmt(p["bpm"], ".0f", " BPM"),
            "Note": pulse_note,
        },
        {"Signal": "Pulse SNR", "Value": _fmt(p["snr_db"], ".1f", " dB"), "Note": ""},
    ]


def quality_note(quality: float | None, min_quality: float) -> str | None:
    """Warning text when input quality is low, else None."""
    if quality is None:
        return None
    if quality < min_quality:
        return f"Low input quality ({quality:.2f} < {min_quality:.2f}): result is UNCERTAIN."
    if quality < min_quality + 0.2:
        return f"Moderate input quality ({quality:.2f}): treat the result with care."
    return None
