"""Deepfake Detection demo.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` only puts app/ on the path
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui_helpers import (  # noqa: E402
    banner_html,
    list_samples,
    media_kind,
    physio_rows,
    quality_note,
    save_upload,
)
from src.utils import load_config, resolve_path  # noqa: E402

st.set_page_config(page_title="Deepfake Detection", page_icon="🕵️", layout="wide")
CFG = load_config()


@st.cache_resource(show_spinner="Loading model (first run only)...")
def get_predictor():
    from src.inference.predictor import Predictor

    return Predictor(CFG)


def show_image_result(res) -> None:
    st.markdown(banner_html(res.decision.to_dict()), unsafe_allow_html=True)
    note = quality_note(res.quality["score"] if res.quality else None, CFG.decision.min_quality)
    if note:
        st.warning(note)
    if not res.face_found:
        st.info("No face was found, so no decision is made.")
        return
    c1, c2, c3 = st.columns(3)
    c1.image(res.face_crop, caption="Detected face", use_column_width=True)
    if res.heatmap_overlay is not None:
        c2.image(
            res.heatmap_overlay, caption="Grad-CAM: regions driving 'fake'", use_column_width=True
        )
    with c3:
        st.metric("P(fake)", f"{res.p_fake:.2f}")
        q = res.quality
        st.metric("Quality", f"{q['score']:.2f}")
        st.caption(
            f"sharpness {q['blur']:.2f} · brightness {q['brightness']:.2f} · "
            f"face size {q['face_size']:.2f}"
        )


def show_video_result(res) -> None:
    from src.inference.plots import plot_blinks, plot_pulse, plot_timeline

    st.markdown(banner_html(res.decision.to_dict()), unsafe_allow_html=True)
    note = quality_note(res.quality, CFG.decision.min_quality)
    if note:
        st.warning(note)
    m = st.columns(4)
    m[0].metric("P(fake), mean", "n/a" if res.p_fake != res.p_fake else f"{res.p_fake:.2f}")
    m[1].metric("Frames with a face", f"{res.face_ratio:.0%}")
    m[2].metric("Frames scored", len(res.frame_scores))
    m[3].metric("Duration analysed", f"{res.duration_sec:.1f} s")

    st.subheader("Fake score over time")
    st.pyplot(plot_timeline(res.times, res.frame_scores, CFG.decision))

    if res.top_frames:
        st.subheader("Most suspicious frames")
        cols = st.columns(len(res.top_frames))
        for col, f in zip(cols, res.top_frames):
            img = f["overlay"] if f["overlay"] is not None else f["crop"]
            col.image(
                img,
                caption=f"t={f['time']:.1f}s · P(fake) {f['p_fake']:.2f}",
                use_column_width=True,
            )

    ph = res.physio
    if ph is not None:
        st.subheader("Physiological signals (prototype)")
        st.caption("Shown as supporting evidence only; they do not change the verdict yet.")
        st.table(physio_rows(ph.summary()))
        c1, c2 = st.columns(2)
        c1.pyplot(plot_blinks(ph.blink, ph.fps, CFG.physio.blink.ear_threshold))
        c2.pyplot(plot_pulse(ph.pulse))


def run(path: Path, kind: str, physio: bool) -> None:
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        st.error(str(e))
        return
    with st.spinner("Analysing..."):
        if kind == "image":
            show_image_result(predictor.predict_image(path))
        else:
            show_video_result(predictor.predict_video(path, physio=physio))


# ------------------------------------------------------------------ page
st.title("🕵️ Deepfake Detection")
st.write(
    "Upload a face image or a short video. The system answers **REAL**, **FAKE** or "
    "**UNCERTAIN** and shows the evidence behind the answer."
)

with st.sidebar:
    st.header("Settings")
    physio = st.checkbox(
        "Blink + pulse analysis (videos)",
        value=True,
        help="Slower: tracks the face on every frame.",
    )
    d = CFG.decision
    st.caption(
        f"Decision rule: FAKE if P(fake) ≥ {d.fake_threshold:.2f}, REAL if ≤ "
        f"{d.real_threshold:.2f}, otherwise UNCERTAIN. UNCERTAIN also when quality < "
        f"{d.min_quality:.2f} or a face is rarely visible."
    )
    st.caption(
        f"Videos: first {CFG.inference.max_video_seconds} s, every "
        f"{CFG.inference.video_frame_step}th frame."
    )

tab_up, tab_demo = st.tabs(["Upload", "Demo samples"])
with tab_up:
    up = st.file_uploader(
        "Image or video", type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv"]
    )
    if up is not None:
        kind = media_kind(up.name)
        path = save_upload(up.getvalue(), up.name)
        if kind == "image":
            st.image(str(path), width=320)
        else:
            st.video(str(path))
        if st.button("Analyse", type="primary"):
            run(path, kind, physio)

with tab_demo:
    samples = list_samples(resolve_path("data/samples"))
    if not samples:
        st.info("No samples found. Put images/videos in data/samples/ (see README).")
    else:
        choice = st.selectbox("Sample", samples, format_func=lambda p: p.name)
        if media_kind(choice.name) == "video":
            st.video(str(choice))
        else:
            st.image(str(choice), width=320)
        st.caption("File names starting with fake_/real_ show the ground truth.")
        if st.button("Analyse sample", type="primary"):
            run(choice, media_kind(choice.name), physio)
