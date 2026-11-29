"""Predict REAL / FAKE / UNCERTAIN for an image or video and save evidence figures.

Examples:
    python scripts/predict.py data/samples/face.jpg
    python scripts/predict.py data/samples/fake_abc.mp4 --out reports/predictions
    python scripts/predict.py clip.mp4 --no-physio
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.inference.plots import plot_blinks, plot_pulse, plot_timeline
from src.inference.predictor import Predictor
from src.utils import get_logger, load_config, resolve_path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("input", help="Image (jpg/png) or video (mp4/avi)")
    parser.add_argument("--config-override", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--out", default="reports/predictions")
    parser.add_argument("--no-physio", action="store_true", help="Skip blink + rPPG")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("predict", cfg.logging.level)
    src = Path(args.input)
    out_dir = resolve_path(args.out) / src.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = Predictor(cfg, weights=args.weights)

    if src.suffix.lower() in VIDEO_EXT:
        res = predictor.predict_video(src, physio=not args.no_physio)
        plot_timeline(res.times, res.frame_scores, cfg.decision).savefig(
            out_dir / "timeline.png", dpi=130
        )
        for i, f in enumerate(res.top_frames):
            if f["overlay"] is not None:
                Image.fromarray(f["overlay"]).save(out_dir / f"top{i + 1}_t{f['time']:.1f}s.png")
        if res.physio is not None:
            plot_blinks(res.physio.blink, res.physio.fps, cfg.physio.blink.ear_threshold).savefig(
                out_dir / "blinks.png", dpi=130
            )
            plot_pulse(res.physio.pulse).savefig(out_dir / "pulse.png", dpi=130)
    else:
        res = predictor.predict_image(src)
        if res.heatmap_overlay is not None:
            Image.fromarray(res.heatmap_overlay).save(out_dir / "gradcam.png")
            Image.fromarray(res.face_crop).save(out_dir / "face.png")

    result = res.to_dict()
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, default=float), encoding="utf-8"
    )
    d = result["decision"]
    log.info(
        "%s -> %s (confidence %.0f%%) | %s",
        src.name,
        d["label"],
        100 * d["confidence"],
        d["reason"],
    )
    if result.get("physio"):
        ph = result["physio"]
        log.info(
            "blinks/min=%.1f | pulse=%s BPM (SNR %s dB, %s)",
            ph["blink"]["blinks_per_min"],
            round(ph["pulse"]["bpm"], 1),
            round(ph["pulse"]["snr_db"], 1),
            ph["pulse"]["reason"],
        )
    log.info("saved evidence to %s", out_dir)


if __name__ == "__main__":
    main()
