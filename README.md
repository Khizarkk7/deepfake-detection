# Deepfake Detection (FYP)

Detects whether an image or video of a human face is **REAL**, **FAKE** or **UNCERTAIN**, with a
confidence score and evidence (Grad-CAM heatmap, per-frame timeline, blink rate, rPPG pulse).
Combines a visual CNN branch with physiological signals.

Team: Khadija (23-CSE-35), Sabahat (23-CSE-18) — DUET Computer Systems Engineering.

## Status

| Phase | Progress | State |
|---|---|---|
| 1. Setup and data access | 0–5% | ✅ repo scaffold |
| 2. Data pipeline | 5–12% | ⏳ |
| 3. Image detector | 12–22% | ⏳ |
| 4. Explainability + confidence | 22–27% | ⏳ |
| 5. Video baseline + physio prototype | 27–37% | ⏳ |
| 6. Demo app + 40% report | 37–40% | ⏳ |

## Repository layout

```
configs/      YAML: paths, thresholds, hyperparameters
data/         raw/ and processed/ (git-ignored)
notebooks/    Kaggle/Colab experiments
src/
  data/       frame extraction, face cropping, datasets, augmentation
  quality/    blur, brightness, face-size scoring
  visual/     CNN model, training, Grad-CAM
  physio/     blink (EAR), head pose, rPPG (POS)
  fusion/     feature fusion (after 40%)
  inference/  predict_image(), predict_video(), decision rule
  utils/      config loader, logging, seeding, metrics
app/          Streamlit demo
models/       saved weights (git-ignored)
reports/      figures, metrics tables
scripts/      command-line entry points
tests/        pytest unit tests
```

## Setup (macOS / Linux)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
pytest
```

> `decord` is installed only on Linux (Kaggle). On macOS, video is read with OpenCV.

## Configuration

All paths, thresholds and hyperparameters live in `configs/default.yaml`.

```python
from src.utils import load_config
cfg = load_config(overrides=["train.epochs=3"])
```

## Engineering standards

- `main` always works; one branch per feature (`feature/data-pipeline`, `feature/rppg`), merged by PR.
- Commit messages: `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`.
- PEP 8 via `black` (line length 100), type hints + docstrings on public functions.
- Fixed seed, pinned requirements, train/val/test split **by video/identity, never by frame**.
- Experiments logged to TensorBoard (`tensorboard --logdir runs`).
