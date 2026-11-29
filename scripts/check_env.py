"""Check that the environment can run the demo (use after setup on a new machine).

    python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import platform
import sys

PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("timm", "timm"),
    ("facenet-pytorch", "facenet_pytorch"),
    ("mediapipe", "mediapipe"),
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("grad-cam", "pytorch_grad_cam"),
    ("streamlit", "streamlit"),
    ("pyarrow", "pyarrow"),
]


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    ok = True
    if sys.version_info[:2] != (3, 12):
        print("  ! Python 3.12 is the tested version")
    for name, module in PACKAGES:
        try:
            mod = importlib.import_module(module)
            print(f"  ok   {name:16s} {getattr(mod, '__version__', '')}")
        except Exception as e:  # noqa: BLE001 - report any import failure
            ok = False
            print(f"  FAIL {name:16s} {type(e).__name__}: {e}")

    from src.utils import get_device, load_config, resolve_path

    cfg = load_config()
    print(f"  device: {get_device(cfg.inference.device)}")
    weights = resolve_path(cfg.paths.models_dir) / cfg.model.weights_file
    if weights.exists():
        print(f"  ok   model weights  {weights}")
    else:
        ok = False
        print(f"  FAIL model weights missing: {weights} (copy image_model.pt there, see README)")
    samples = resolve_path("data/samples")
    n = len(list(samples.glob("*"))) if samples.is_dir() else 0
    print(f"  demo samples: {n} file(s) in {samples}")
    print("READY" if ok else "NOT READY - fix the FAIL lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
