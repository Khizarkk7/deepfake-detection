"""Tests for blink, rPPG, predictor aggregation and result plots (synthetic data only)."""

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from src.data.faces import FaceCrop
from src.inference.decision import FAKE, REAL, UNCERTAIN
from src.inference.plots import plot_blinks, plot_pulse, plot_pulse_comparison, plot_timeline
from src.inference.predictor import Predictor
from src.physio.blink import LEFT_EYE, RIGHT_EYE, analyze_blinks, detect_blinks, eye_aspect_ratio
from src.physio.rppg import fill_gaps, pulse_from_trace
from src.utils import load_config

CFG = load_config()
RPPG = CFG.physio.rppg


# ---------------------------------------------------------------- blink
def _eye(openness: float) -> np.ndarray:
    """Six eye points p1..p6 with corner distance 1.0 and lid gap ``openness``."""
    h = openness / 2
    return np.array([[0, 0], [0.33, -h], [0.66, -h], [1, 0], [0.66, h], [0.33, h]], float)


def test_ear_open_vs_closed():
    assert eye_aspect_ratio(_eye(0.6)) == pytest.approx(0.6)
    assert eye_aspect_ratio(_eye(0.05)) < 0.21


def test_detect_blinks_runs_and_nan():
    ear = np.array([0.3, 0.1, 0.1, 0.3, 0.1, 0.3, 0.1, 0.1, 0.1, np.nan, 0.1, 0.1])
    assert detect_blinks(ear, 0.21, 2) == [(1, 2), (6, 8), (10, 11)]  # single-frame dip ignored


def _landmarks(openness: float) -> np.ndarray:
    pts = np.zeros((478, 2), np.float32)
    pts[list(LEFT_EYE)] = _eye(openness)
    pts[list(RIGHT_EYE)] = _eye(openness) + [3, 0]
    return pts


def test_analyze_blinks_rate():
    fps = 30
    seq = []
    for second in range(60):  # 60 s, one 3-frame blink every 4 s -> 15 blinks/min
        for f in range(fps):
            closed = second % 4 == 0 and f < 3
            seq.append(_landmarks(0.05 if closed else 0.6))
    r = analyze_blinks(seq, fps, 0.21, 2)
    assert r.blink_count == 15
    assert r.blinks_per_min == pytest.approx(15.0)
    assert r.mean_blink_ms == pytest.approx(100.0)


def test_analyze_blinks_no_face():
    r = analyze_blinks([None] * 10, 30)
    assert r.blink_count == 0 and np.isnan(r.blinks_per_min)


# ---------------------------------------------------------------- rPPG
def _skin_trace(bpm: float, seconds: float, fps: float, noise: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    base = np.array([150.0, 110.0, 90.0])
    strength = np.array([0.33, 0.77, 0.53])  # pulse is strongest in green, as in real skin
    drift = 2.0 * np.sin(2 * np.pi * 0.05 * t)[:, None]  # slow lighting change
    return base + drift + pulse[:, None] * strength + rng.normal(0, noise, (len(t), 3))


@pytest.mark.parametrize("method", ["POS", "CHROM"])
@pytest.mark.parametrize("bpm", [60, 72, 110])
def test_rppg_recovers_bpm(method, bpm):
    trace = _skin_trace(bpm, seconds=20, fps=30)
    r = pulse_from_trace(trace, 30, {**RPPG, "method": method})
    assert r.valid
    assert r.bpm == pytest.approx(bpm, abs=3)
    assert r.snr_db > 0 and r.reliable and r.reason == "ok"


def test_rppg_noise_is_flagged_unreliable():
    rng = np.random.default_rng(1)
    trace = 120 + rng.normal(0, 1.0, (600, 3))  # no pulse at all
    r = pulse_from_trace(trace, 30, RPPG)
    assert not r.reliable and ("not reliable" in r.reason or not r.valid)


def test_rppg_rejects_short_clip():
    r = pulse_from_trace(_skin_trace(72, 2, 30), 30, RPPG)
    assert not r.valid and "too short" in r.reason


def test_rppg_unknown_method():
    with pytest.raises(ValueError):
        pulse_from_trace(_skin_trace(72, 10, 30), 30, {**RPPG, "method": "XYZ"})


def test_fill_gaps_interpolates():
    trace = fill_gaps([np.array([0.0, 0, 0]), None, np.array([2.0, 2, 2])])
    assert trace[1].tolist() == [1.0, 1.0, 1.0]


# ---------------------------------------------------------------- predictor
class ConstModel(nn.Module):
    """Returns a fixed logit so P(fake) is known; has a conv so Grad-CAM could attach."""

    def __init__(self, p_fake: float) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 3)
        self.logit = float(np.log(p_fake / (1 - p_fake)))

    def forward(self, x):
        return torch.full((x.shape[0], 1), self.logit) + 0 * self.conv(x).mean()


class StubDetector:
    """Finds a face on every call, never, or ("alternate") on every 4th call."""

    def __init__(self, mode: str = "always") -> None:
        self.mode, self.calls = mode, 0

    def detect(self, image):
        self.calls += 1
        if self.mode == "never" or (self.mode == "alternate" and self.calls % 4):
            return None
        rng = np.random.default_rng(self.calls)
        crop = rng.integers(60, 200, (224, 224, 3), dtype=np.uint8)
        return FaceCrop(crop, (0, 0, 200, 200), 0.99)


def _predictor(p_fake, detector="always"):
    return Predictor(
        CFG,
        model=ConstModel(p_fake),
        detector=StubDetector(detector),
        device="cpu",
        enable_gradcam=False,
    )


@pytest.fixture
def tiny_video(tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(100):
        w.write(np.full((48, 64, 3), 100, np.uint8))
    w.release()
    return path


def test_predict_image_fake_and_real():
    img = np.zeros((300, 300, 3), np.uint8)
    assert _predictor(0.95).predict_image(img).decision.label == FAKE
    res = _predictor(0.05).predict_image(img)
    assert res.decision.label == REAL and res.face_found and res.quality is not None


def test_predict_image_no_face_is_uncertain():
    res = _predictor(0.95, "never").predict_image(np.zeros((64, 64, 3), np.uint8))
    assert res.decision.label == UNCERTAIN and "no face" in res.decision.reason
    assert not res.face_found


def test_predict_video_aggregates(tiny_video):
    res = _predictor(0.9).predict_video(tiny_video, physio=False)
    assert res.decision.label == FAKE
    assert len(res.frame_scores) == 10  # 100 frames, step 10
    assert res.p_fake == pytest.approx(0.9, abs=1e-4)
    assert res.times[1] == pytest.approx(0.4, abs=0.02)
    assert res.to_dict()["n_scored_frames"] == 10


def test_predict_video_low_face_ratio_is_uncertain(tiny_video):
    res = _predictor(0.9, "alternate").predict_video(tiny_video, physio=False)
    assert res.face_ratio < CFG.inference.min_face_ratio
    assert res.decision.label == UNCERTAIN


def test_predict_video_respects_max_seconds(tiny_video):
    cfg = load_config(overrides=["inference.max_video_seconds=2"])
    p = Predictor(
        cfg, model=ConstModel(0.5), detector=StubDetector(), device="cpu", enable_gradcam=False
    )
    res = p.predict_video(tiny_video, physio=False)
    assert max(res.times) < 2.0 and len(res.frame_scores) == 5


def test_missing_weights_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="image_model.pt"):
        Predictor(CFG, weights=tmp_path / "nope.pt", detector=StubDetector(), device="cpu")


# ---------------------------------------------------------------- plots
def test_plots_build():
    plot_timeline([0, 0.4, 0.8], [0.2, 0.5, 0.9], CFG.decision)
    plot_timeline([], [], CFG.decision)
    seq = [_landmarks(0.6)] * 30 + [_landmarks(0.05)] * 3 + [_landmarks(0.6)] * 30
    plot_blinks(analyze_blinks(seq, 30), 30, 0.21)
    good = pulse_from_trace(_skin_trace(72, 10, 30), 30, RPPG)
    bad = pulse_from_trace(_skin_trace(72, 1, 30), 30, RPPG)
    plot_pulse(good)
    plot_pulse(bad)
    plot_pulse_comparison({"REAL": good, "FAKE": bad})


# ---------------------------------------------------------------- landmark crop mapping
class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_facemesh_tracker_crops_small_face_and_maps_back():
    """A small face in a big frame: detector box -> crop -> mesh -> full-frame coordinates."""
    from src.physio.landmarks import FaceMeshTracker

    tracker = FaceMeshTracker(margin=0.5)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    seen = {}
    box = _Obj(xmin=1000 / 1920, ymin=300 / 1080, width=100 / 1920, height=100 / 1080)
    det = _Obj(score=[0.9], location_data=_Obj(relative_bounding_box=box))
    tracker._detector = _Obj(process=lambda img: _Obj(detections=[det]), close=lambda: None)

    def mesh(crop):
        seen["shape"] = crop.shape
        pts = [_Obj(x=0.5, y=0.5)] * 478  # crop centre
        return _Obj(multi_face_landmarks=[_Obj(landmark=pts)])

    tracker._mesh = _Obj(process=mesh, close=lambda: None)
    pts = tracker.landmarks(frame)
    assert seen["shape"][:2] == pytest.approx((200, 200), abs=1)  # 100 px * (1 + 2*0.5)
    assert pts.shape == (478, 2)
    assert pts[0] == pytest.approx([1050, 350], abs=1)  # face centre in full-frame pixels
    tracker.landmarks(frame)  # second frame reuses previous landmarks instead of the detector
    tracker.close()
