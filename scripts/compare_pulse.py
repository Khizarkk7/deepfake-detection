"""Plot rPPG pulse (signal + spectrum) and blink stats for a REAL vs a FAKE video.

Best with a DFDC fake and the original it was made from (same person and scene).

Example:
    python scripts/compare_pulse.py --real data/samples/real_x.mp4 --fake data/samples/fake_y.mp4
"""

from __future__ import annotations

import argparse
import json

from src.inference.plots import plot_pulse_comparison
from src.physio import analyze_physio
from src.utils import get_logger, load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--real", required=True)
    parser.add_argument("--fake", required=True)
    parser.add_argument("--config-override", default=None)
    parser.add_argument("--name", default="pulse_real_vs_fake")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("compare_pulse", cfg.logging.level)
    results = {}
    for label, path in (("REAL", args.real), ("FAKE", args.fake)):
        r = analyze_physio(path, cfg.physio)
        results[label] = r
        log.info("%s %s | %s", label, path, json.dumps(r.summary(), default=float))

    fig_dir = resolve_path(cfg.paths.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig = plot_pulse_comparison({k: v.pulse for k, v in results.items()})
    out = fig_dir / f"{args.name}.png"
    fig.savefig(out, dpi=150)
    (fig_dir / f"{args.name}.json").write_text(
        json.dumps({k: v.summary() for k, v in results.items()}, indent=2, default=float),
        encoding="utf-8",
    )
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
