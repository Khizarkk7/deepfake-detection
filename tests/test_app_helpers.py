"""Tests for the Streamlit app's pure helpers."""

from app.ui_helpers import (
    banner_html,
    list_samples,
    media_kind,
    physio_rows,
    quality_note,
    save_upload,
)


def test_media_kind():
    assert media_kind("a.MP4") == "video"
    assert media_kind("face.jpeg") == "image"
    assert media_kind("notes.txt") is None


def test_save_upload_and_list_samples(tmp_path):
    p = save_upload(b"abc", "../../evil/clip.mp4", tmp_path)
    assert p.parent == tmp_path and p.read_bytes() == b"abc"  # path stripped to the name
    (tmp_path / "x.txt").write_text("no")
    (tmp_path / "a.jpg").write_bytes(b"")
    assert [s.name for s in list_samples(tmp_path)] == ["a.jpg", "clip.mp4"]
    assert list_samples(tmp_path / "missing") == []


def test_banner_html():
    html = banner_html({"label": "FAKE", "confidence": 0.9, "reason": "P(fake) 0.95 >= 0.70"})
    assert "FAKE" in html and "90%" in html and "#d62728" in html


def test_physio_rows_handles_nan_and_flag():
    summary = {
        "face_ratio": 1.0,
        "blink": {"blinks_per_min": float("nan"), "blink_count": 0},
        "pulse": {"bpm": 122.0, "snr_db": -6.2, "reliable": False, "reason": "weak signal"},
    }
    rows = {r["Signal"]: r for r in physio_rows(summary)}
    assert rows["Blink rate"]["Value"] == "n/a"
    assert rows["Pulse (rPPG)"]["Note"] == "weak signal"
    assert physio_rows(None) == []


def test_quality_note():
    assert quality_note(None, 0.4) is None
    assert "Low" in quality_note(0.2, 0.4)
    assert "Moderate" in quality_note(0.5, 0.4)
    assert quality_note(0.9, 0.4) is None
