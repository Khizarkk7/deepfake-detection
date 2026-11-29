"""Remote photoplethysmography (rPPG): pulse from subtle skin-colour changes.

Pipeline: skin ROIs (forehead + cheeks) -> mean RGB per frame -> POS or CHROM ->
band-pass 0.7-4 Hz -> FFT -> BPM and SNR.

References:
    POS:   Wang et al., "Algorithmic Principles of Remote PPG", IEEE TBME 2017.
    CHROM: de Haan & Jeanne, "Robust Pulse Rate From Chrominance-Based rPPG", IEEE TBME 2013.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from scipy.signal import butter, filtfilt

# Face Mesh landmark polygons for skin regions with little motion and no hair/eyes.
FOREHEAD = (109, 10, 338, 337, 336, 285, 8, 55, 107, 108)
LEFT_CHEEK = (116, 117, 118, 119, 100, 142, 203, 206, 207, 147, 123)
RIGHT_CHEEK = (345, 346, 347, 348, 329, 371, 423, 426, 427, 376, 352)
ROIS = (FOREHEAD, LEFT_CHEEK, RIGHT_CHEEK)


@dataclass
class PulseResult:
    bpm: float = float("nan")
    snr_db: float = float("nan")
    fps: float = 0.0
    signal: list[float] = field(default_factory=list)  # filtered pulse signal
    freqs_bpm: list[float] = field(default_factory=list)  # spectrum x-axis (in-band)
    power: list[float] = field(default_factory=list)  # normalized spectrum
    valid: bool = False
    reliable: bool = False  # valid AND SNR >= min_snr_db: a clear heartbeat peak
    reason: str = ""

    def summary(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("signal", "freqs_bpm", "power")}


def roi_mean_rgb(frame: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """Mean RGB over the forehead + cheek polygons; ``None`` if the mask is empty."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for roi in ROIS:
        cv2.fillPoly(mask, [points[list(roi)].astype(np.int32)], 255)
    if mask.sum() == 0:
        return None
    return np.array(cv2.mean(frame, mask=mask)[:3], dtype=np.float64)


def fill_gaps(values: list[np.ndarray | None]) -> np.ndarray:
    """Stack per-frame RGB (``None`` = no face) into (N, 3), linearly interpolating gaps."""
    trace = np.full((len(values), 3), np.nan)
    for i, v in enumerate(values):
        if v is not None:
            trace[i] = v
    valid = ~np.isnan(trace[:, 0])
    if valid.sum() >= 2 and not valid.all():
        idx = np.arange(len(trace))
        for c in range(3):
            trace[:, c] = np.interp(idx, idx[valid], trace[valid, c])
    return trace


def extract_rgb_trace(frames: list[np.ndarray], landmarks: list[np.ndarray | None]) -> np.ndarray:
    """(N, 3) mean skin RGB per frame from frames + landmarks, gaps interpolated."""
    return fill_gaps(
        [None if pts is None else roi_mean_rgb(f, pts) for f, pts in zip(frames, landmarks)]
    )


def pos(rgb: np.ndarray, fps: float, window_sec: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin pulse signal from an (N, 3) RGB trace (overlap-add)."""
    n = len(rgb)
    w = max(2, int(round(window_sec * fps)))
    h = np.zeros(n)
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for start in range(0, n - w + 1):
        block = rgb[start : start + w]
        mean = block.mean(axis=0)
        if np.any(mean <= 0):
            continue
        cn = (block / mean).T  # (3, w) temporal normalization
        s = proj @ cn
        std1 = s[1].std()
        alpha = s[0].std() / std1 if std1 > 1e-12 else 0.0
        piece = s[0] + alpha * s[1]
        h[start : start + w] += piece - piece.mean()
    return h


def chrom(rgb: np.ndarray) -> np.ndarray:
    """CHROM pulse signal from an (N, 3) RGB trace."""
    norm = rgb / np.clip(rgb.mean(axis=0), 1e-9, None)
    x = 3 * norm[:, 0] - 2 * norm[:, 1]
    y = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
    alpha = x.std() / y.std() if y.std() > 1e-12 else 0.0
    return x - alpha * y


def bandpass(signal: np.ndarray, fps: float, low: float, high: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth band-pass."""
    nyq = fps / 2.0
    high = min(high, nyq * 0.99)
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def estimate_bpm(
    signal: np.ndarray, fps: float, low: float, high: float
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Peak frequency in [low, high] Hz -> (bpm, snr_db, freqs_bpm, normalized_power).

    SNR compares power within +-0.1 Hz of the peak (and its first harmonic) with the rest of
    the band; higher means a cleaner pulse.
    """
    n_fft = max(4096, 1 << int(np.ceil(np.log2(len(signal)))))
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)
    band = (freqs >= low) & (freqs <= high)
    f_band, p_band = freqs[band], spectrum[band]
    if p_band.size == 0 or p_band.max() <= 0:
        return float("nan"), float("nan"), f_band * 60, p_band
    peak = f_band[int(np.argmax(p_band))]
    near = (np.abs(f_band - peak) <= 0.1) | (np.abs(f_band - 2 * peak) <= 0.1)
    signal_power, noise_power = p_band[near].sum(), p_band[~near].sum()
    snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float("inf")
    return float(peak * 60.0), float(snr), f_band * 60.0, p_band / p_band.max()


def pulse_from_trace(rgb: np.ndarray, fps: float, rppg_cfg) -> PulseResult:
    """Run POS/CHROM + filtering + spectral peak on an (N, 3) RGB trace."""
    result = PulseResult(fps=fps)
    if fps <= 0 or np.isnan(rgb).all():
        result.reason = "no skin signal"
        return result
    seconds = len(rgb) / fps
    if seconds < rppg_cfg["min_seconds"]:
        result.reason = f"clip too short ({seconds:.1f}s < {rppg_cfg['min_seconds']}s)"
        return result
    method = str(rppg_cfg["method"]).upper()
    if method == "POS":
        raw = pos(rgb, fps, rppg_cfg["window_sec"])
    elif method == "CHROM":
        raw = chrom(rgb)
    else:
        raise ValueError(f"Unknown rPPG method '{method}' (use POS or CHROM)")
    low, high = rppg_cfg["low_hz"], rppg_cfg["high_hz"]
    filtered = bandpass(raw, fps, low, high, rppg_cfg["filter_order"])
    bpm, snr, f_bpm, power = estimate_bpm(filtered, fps, low, high)
    result.bpm, result.snr_db = bpm, snr
    result.signal, result.freqs_bpm, result.power = (
        filtered.tolist(),
        f_bpm.tolist(),
        power.tolist(),
    )
    result.valid = not np.isnan(bpm)
    min_snr = float(rppg_cfg.get("min_snr_db", 0.0))
    result.reliable = result.valid and snr >= min_snr
    if not result.valid:
        result.reason = "no spectral peak"
    elif not result.reliable:
        result.reason = f"weak signal (SNR {snr:.1f} dB < {min_snr:.0f} dB): BPM not reliable"
    else:
        result.reason = "ok"
    return result


def analyze_pulse(
    frames: list[np.ndarray], landmarks: list[np.ndarray | None], fps: float, rppg_cfg
) -> PulseResult:
    """Full rPPG from frames + Face Mesh landmarks."""
    return pulse_from_trace(extract_rgb_trace(frames, landmarks), fps, rppg_cfg)
