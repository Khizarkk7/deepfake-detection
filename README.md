# Deepfake Detection (FYP)

Detects whether an image or video of a human face is **REAL**, **FAKE** or **UNCERTAIN**, with a
confidence score and evidence: Grad-CAM heatmap, per-frame fake-score timeline, blink rate and rPPG
pulse. A visual CNN branch is combined with physiological signals.

Team: Khadija (23-CSE-35), Sabahat (23-CSE-18) — DUET Computer Systems Engineering.

## Status: 40% milestone complete

| Phase | Progress | State |
|---|---|---|
| 1. Setup and data access | 0–5% | ✅ repo, config, Kaggle datasets |
| 2. Data pipeline | 5–12% | ✅ frames, MTCNN face crops, grouped splits, augmentation |
| 3. Image detector | 12–22% | ✅ EfficientNet-B0, all-test AUC 0.995 incl. modern generators |
| 4. Explainability + confidence | 22–27% | ✅ Grad-CAM, quality score, REAL/FAKE/UNCERTAIN rule |
| 5. Video baseline + physio prototype | 27–37% | ✅ DFDC video AUC 0.992, blink (EAR), rPPG (POS) |
| 6. Demo app + 40% report | 37–40% | ✅ Streamlit app, [results](reports/RESULTS.md) |

## Results (Run A, deployed model)

| Test set | Accuracy | F1 | AUC | EER |
|---|---|---|---|---|
| 140k real/fake faces (3,000 images) | 0.959 | 0.959 | 0.995 | 0.033 |
| DFDC frames (1,751) | 0.945 | 0.962 | 0.983 | 0.051 |
| DFDC videos (62) | 0.968 | 0.978 | 0.992 | 0.011 |
| Modern generators: Midjourney, SD, DALL·E, SFHQ, face swap (8,335) | 0.979 | 0.981 | 0.998 | 0.020 |
| All test sets (13,086) | 0.970 | 0.973 | 0.995 | 0.030 |

Unseen generator (StyleGAN3, never trained on): 61% of fakes caught. Details, threshold analysis and limitations: [reports/RESULTS.md](reports/RESULTS.md).

## How it works

```
image / video
   │  frames (every 10th, ≤ 60 s)
   ▼
MTCNN face crop ──► quality score (blur, brightness, face size)
   │                         │
   ▼                         │
EfficientNet-B0 → P(fake) ───┼──► decision rule ──► REAL / FAKE / UNCERTAIN + confidence
   │  (mean over frames)     │
   ▼                         │
Grad-CAM heatmap             │
                             │
video ─► Face Mesh (detect → crop → 478 landmarks, every frame)
            ├─► Eye Aspect Ratio ─► blinks / min
            └─► forehead + cheek skin colour ─► POS rPPG ─► BPM + SNR   (supporting evidence)
```

Decision rule: FAKE if P(fake) ≥ 0.70, REAL if ≤ 0.30, otherwise UNCERTAIN. Also UNCERTAIN when
quality < 0.40, no face is found, or a face is visible in < 30% of sampled video frames.

## Setup

Python **3.12 (64-bit)** is the tested version. Versions are pinned: facenet-pytorch needs
torch 2.2.x and NumPy 1.26.

### Windows (PowerShell)

1. Install Python 3.12 64-bit from python.org (tick *Add python.exe to PATH*), Git, and the
   [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe),
   which torch and mediapipe need.
2. Then:

```powershell
git clone -b ks-dev https://github.com/Khizarkk7/deepfake-detection.git
cd deepfake-detection
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

### macOS / Linux

```bash
git clone -b ks-dev https://github.com/Khizarkk7/deepfake-detection.git
cd deepfake-detection
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

`decord` is installed only on Linux (Kaggle). Elsewhere video is read with OpenCV.

### Model weights and demo samples (not in git)

Weights and videos are too large for git. Copy them from `results.zip` (the Kaggle output), or from
another machine where the project already runs:

```
models/image_model.pt          # trained model, ~16 MB
data/samples/fake_*.mp4        # optional demo videos (DFDC test split)
data/samples/real_*.mp4
```

Then check the setup. It prints `READY` when everything is in place:

```
python scripts/check_env.py
pytest
```

The same commands work in PowerShell; forward slashes in paths are fine on Windows.

## Usage

### Demo app

```
streamlit run app/streamlit_app.py
```

Open http://localhost:8501, then either upload an image or video, or use the **Demo samples** tab.
The first analysis loads the model, which takes a few seconds. Videos take about 10–30 s on CPU with
blink and pulse analysis on; switch that off in the sidebar for speed.

### Command line

```
python scripts/predict.py data/samples/fake_abofeumbvv.mp4        # evidence -> reports/predictions/
python scripts/predict.py face.jpg
python scripts/compare_pulse.py --real data/samples/real_ccfoszqabv.mp4 --fake data/samples/fake_acqfdwsrhi.mp4
```

### Training (Kaggle, GPU T4 ×2)

Training runs on Kaggle, not on the laptop. Open `notebooks/kaggle_train.ipynb` on Kaggle, add the
inputs `xhlulu/140k-real-and-fake-faces` and the `deepfake-detection-challenge` competition, then
*Save Version → Save & Run All (Commit)*. This takes about 35 min. Download `results.zip` from the
**Output** tab. The pipeline it runs:

```
python scripts/make_splits.py        --config-override configs/kaggle.yaml
python scripts/build_video_crops.py  --config-override configs/kaggle.yaml
python scripts/train_image.py        --config-override configs/kaggle.yaml --data both
python scripts/evaluate_image.py     --config-override configs/kaggle.yaml --data image|video
python scripts/tune_thresholds.py    --config-override configs/kaggle.yaml --data both
python scripts/make_heatmaps.py      --config-override configs/kaggle.yaml --data image|video
```

## Repository layout

```
app/          Streamlit demo (streamlit_app.py) + testable helpers (ui_helpers.py)
configs/      default.yaml (all paths, thresholds, hyperparameters), kaggle.yaml (overrides)
data/         raw/, processed/, samples/ (git-ignored)
models/       trained weights (git-ignored)
notebooks/    kaggle_train.ipynb
reports/      RESULTS.md, metrics JSON, ROC / confusion / Grad-CAM / pulse figures
scripts/      command-line entry points
src/
  data/       frame sampling, MTCNN face crops, splits, datasets, augmentation
  quality/    blur, brightness, face-size score
  visual/     EfficientNet model, training, evaluation, Grad-CAM
  physio/     Face Mesh tracking, blink (EAR), rPPG (POS / CHROM)
  inference/  Predictor (image / video), decision rule, result plots
  utils/      config loader, logging, seeding, metrics
tests/        pytest unit tests (synthetic data, no downloads)
```

## Configuration

All paths, thresholds and hyperparameters live in `configs/default.yaml`. Every script accepts
`--config-override file.yaml` and dotted overrides:

```
python scripts/predict.py clip.mp4 decision.fake_threshold=0.8
```

## Engineering standards

- `main` always works. Development happens on `ks-dev` and is merged by PR.
- Commit messages: `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`.
- PEP 8 via `black` (line length 100), type hints and docstrings on public functions.
- Fixed seed, pinned requirements, train/val/test split **by video/identity, never by frame**.
- Experiments logged to TensorBoard (`tensorboard --logdir runs`).
