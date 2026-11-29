"""Matplotlib figures for results: fake-score timeline, blink EAR, rPPG pulse."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

FAKE_COLOR, REAL_COLOR, NEUTRAL = "#d62728", "#2ca02c", "#1f77b4"


def plot_timeline(times, scores, decision_cfg, title: str = "Fake score per frame") -> Figure:
    """P(fake) over time with REAL/FAKE threshold bands."""
    fig, ax = plt.subplots(figsize=(8, 3))
    fake_t, real_t = decision_cfg["fake_threshold"], decision_cfg["real_threshold"]
    ax.axhspan(fake_t, 1.0, color=FAKE_COLOR, alpha=0.08)
    ax.axhspan(0.0, real_t, color=REAL_COLOR, alpha=0.08)
    ax.axhline(fake_t, color=FAKE_COLOR, ls="--", lw=1, label=f"FAKE ≥ {fake_t:.2f}")
    ax.axhline(real_t, color=REAL_COLOR, ls="--", lw=1, label=f"REAL ≤ {real_t:.2f}")
    if len(times):
        ax.plot(times, scores, marker="o", ms=3, lw=1.5, color=NEUTRAL, label="P(fake)")
        ax.axhline(float(np.mean(scores)), color="gray", lw=1, label=f"mean {np.mean(scores):.2f}")
    ax.set(xlabel="time (s)", ylabel="P(fake)", ylim=(-0.02, 1.02), title=title)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def plot_blinks(blink, fps: float, threshold: float) -> Figure:
    """EAR curve with the closed-eye threshold and detected blinks shaded."""
    ear = np.asarray(blink.ear, dtype=float)
    t = np.arange(len(ear)) / fps if fps > 0 else np.arange(len(ear))
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(t, ear, lw=1, color=NEUTRAL, label="eye aspect ratio")
    ax.axhline(threshold, color=FAKE_COLOR, ls="--", lw=1, label=f"closed < {threshold}")
    for s, e in blink.blink_frames:
        ax.axvspan(t[s], t[e], color="orange", alpha=0.35)
    rate = blink.blinks_per_min
    rate_txt = "n/a" if np.isnan(rate) else f"{rate:.1f}/min"
    ax.set(xlabel="time (s)", ylabel="EAR", title=f"Blinks: {blink.blink_count} ({rate_txt})")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    return fig


def plot_pulse(pulse, title: str = "rPPG pulse") -> Figure:
    """Filtered pulse signal (left) and its spectrum with the BPM peak (right)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [2, 1]})
    if not pulse.valid:
        for a in (a1, a2):
            a.text(0.5, 0.5, f"no pulse estimate\n({pulse.reason})", ha="center", va="center")
            a.set_axis_off()
        fig.suptitle(title)
        fig.tight_layout()
        return fig
    sig = np.asarray(pulse.signal)
    t = np.arange(len(sig)) / pulse.fps
    a1.plot(t, sig, lw=1, color=FAKE_COLOR)
    a1.set(xlabel="time (s)", ylabel="amplitude", title=title)
    a2.plot(pulse.freqs_bpm, pulse.power, color=NEUTRAL)
    a2.axvline(pulse.bpm, color=FAKE_COLOR, ls="--", lw=1)
    flag = "" if getattr(pulse, "reliable", True) else " (not reliable)"
    a2.set(
        xlabel="BPM", ylabel="power", title=f"{pulse.bpm:.0f} BPM, SNR {pulse.snr_db:.1f} dB{flag}"
    )
    fig.tight_layout()
    return fig


def plot_pulse_comparison(pulses: dict, title: str = "rPPG: real vs fake") -> Figure:
    """Rows of (signal, spectrum) for several labelled PulseResults, e.g. {"REAL": a, "FAKE": b}."""
    n = len(pulses)
    fig, axes = plt.subplots(
        n, 2, figsize=(10, 2.6 * n), squeeze=False, gridspec_kw={"width_ratios": [2, 1]}
    )
    for row, (name, p) in enumerate(pulses.items()):
        color = FAKE_COLOR if "FAKE" in name.upper() else REAL_COLOR
        a1, a2 = axes[row]
        if not p.valid:
            a1.text(0.5, 0.5, f"{name}: no estimate ({p.reason})", ha="center", va="center")
            a1.set_axis_off()
            a2.set_axis_off()
            continue
        sig = np.asarray(p.signal)
        a1.plot(np.arange(len(sig)) / p.fps, sig, lw=1, color=color)
        a1.set(ylabel=name, xlabel="time (s)")
        a2.plot(p.freqs_bpm, p.power, color=color)
        a2.axvline(p.bpm, color="k", ls="--", lw=1)
        flag = "" if getattr(p, "reliable", True) else " (not reliable)"
        a2.set(xlabel="BPM", title=f"{p.bpm:.0f} BPM | SNR {p.snr_db:.1f} dB{flag}")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
