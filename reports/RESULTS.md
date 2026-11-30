# Results – 40% milestone

**Deployed model: Run A** (`models/image_model.pt`). EfficientNet-B0 (ImageNet-pretrained, timm),
1 logit = P(fake), 224×224 face crops (MTCNN, 20% margin). Trained on Kaggle (2×T4), AdamW + OneCycle,
AMP, best checkpoint by validation AUC. Splits are fixed (seed 42); DFDC is split **by original video**
so a fake and its source never sit in different splits.

## Run A – multi-generator model (deployed)

Trained 8 epochs (best = epoch 8) on 60,761 faces: 140k (StyleGAN) + DFDC (face swap) + modern
generators (Midjourney, Stable Diffusion, DALL·E, SFHQ, face swap, SD 1.4) + 25,000 extra real faces.
New augmentation: screenshot-style downscale (p 0.3), WebP/JPEG re-encoding (p 0.4), framing jitter
(p 0.5), colour jitter (p 0.3). Reports: `runA_multigen/`.

| Test set | Samples | Accuracy | F1 | AUC | EER |
|---|---|---|---|---|---|
| 140k images | 3,000 | 0.959 | 0.959 | 0.995 | 0.033 |
| DFDC frames | 1,751 | 0.945 | 0.962 | 0.983 | 0.051 |
| DFDC videos (mean of frames) | 62 | 0.968 | 0.978 | 0.992 | 0.011 |
| **Modern generators** | 8,335 | **0.979** | **0.981** | **0.998** | **0.020** |
| **All test sets** | 13,086 | **0.970** | **0.973** | **0.995** | **0.030** |

Share of test fakes decided FAKE (P(fake) ≥ 0.70), per generator:

| SD (philosopher0808) | SD 1.4 | Midjourney | face swap | SFHQ | SD (GFW) | DALL·E |
|---|---|---|---|---|---|---|
| 100% | 99.2% | 98.6% | 97.4% | 94.9% | 94.5% | **61.8%** |

Real faces (GFW) wrongly decided FAKE: 0.9%. DALL·E is weak because it had only 676 images.

**Unseen generator** (never trained on): StyleGAN3 faces (`troykueh`, 3,000): 61.3% decided FAKE,
15.3% UNCERTAIN, 23.3% REAL; its 3,000 real faces: 75.6% REAL, 13.1% wrongly FAKE. Cross-generator
detection remains the main limitation. A second unseen set (`shanmuk4622` HybridForensics) was
discarded after inspection: its "fake" folders contain food photos and anime, not faces.

Compared with Run 2, Run A trades 1.2 points of accuracy on the 140k images (0.971 → 0.959) for
detecting modern generators that Run 2 missed almost completely (see the manual tests below).

Thresholds on Run A's validation set (13,120 faces): 0.30 / 0.70 decides 97.6% with 98.2% accuracy;
the tuner's 0.45 / 0.55 decides 99.4% with 97.5% accuracy. 0.30 / 0.70 is kept.

**Run B** (12 epochs, DALL·E held out as a second unseen set) reached validation accuracy 0.981 /
AUC 0.998 at epoch 11, but the Kaggle job failed after training; it is not deployed. Follow-up work.

## Earlier runs (history)

Runs 1 and 2 used 5 epochs and no modern-generator data.

## Test-set metrics (runs 1–2)

| Run | Training data | Test set | Samples | Accuracy | F1 | AUC | EER |
|---|---|---|---|---|---|---|---|
| 1 | 140k images | 140k images (frames) | 3,000 | 0.969 | 0.969 | 0.996 | 0.031 |
| 1 | 140k images | DFDC frames (smoke subset) | 71 | 0.451 | 0.093 | 0.939 | 0.181 |
| **2** | **140k images + DFDC crops** | **140k images (frames)** | **3,000** | **0.971** | **0.971** | **0.996** | **0.029** |
| **2** | 140k images + DFDC crops | DFDC frames | 1,751 | 0.942 | 0.960 | 0.982 | 0.060 |
| **2** | 140k images + DFDC crops | **DFDC videos** (mean of frames) | 62 | **0.968** | **0.978** | **0.995** | 0.053 |

Run 1 had good AUC but called almost every DFDC frame REAL at the 0.5 cut-off (recall 0.05):
the generator artefacts in StyleGAN images differ from DFDC face swaps (**domain gap**). Adding
DFDC training crops (run 2) fixed this without hurting the image test. Run 1's DFDC rows come from a
3-video smoke subset and are only indicative. Run 2 was the deployed model until Run A (kept as `models/image_model_run2.pt`).

Run 2 confusion matrices (rows = truth REAL/FAKE, columns = predicted REAL/FAKE):
images `[[1463, 37], [51, 1449]]`, DFDC videos `[[15, 1], [1, 45]]`.
2 of the 64 DFDC test videos had no detectable face in the sampled frames and are not scored.

Figures: `run2_both/*_roc.png`, `run2_both/*_cm.png`.

## Decision rule (REAL / FAKE / UNCERTAIN)

FAKE if P(fake) ≥ 0.70, REAL if ≤ 0.30, otherwise UNCERTAIN; also UNCERTAIN when quality < 0.40, no
face is found, or a face is visible in < 30% of sampled video frames.

| Thresholds (REAL ≤ / FAKE ≥) | Coverage (decided) | Accuracy on decided |
|---|---|---|
| **0.30 / 0.70 (used)** | 96.9% | **97.3%** |
| 0.45 / 0.55 (tuner suggestion) | 99.2% | 96.2% |

Run 2: measured on its validation set (images + DFDC frames). We keep 0.30 / 0.70: abstaining on 3% of
inputs buys a lower error rate, which matters more for a forensic tool than answering everything.

## Explainability

Grad-CAM on the last conv layer (`conv_head`) for the "fake" logit:
`run2_both/figures/gradcam_image.png`, `run2_both/figures/gradcam_video.png` (5 real + 5 fake each).
19 of the 20 examples are correct. The one real face at P(fake) = 0.51 lands in the UNCERTAIN band,
so it is not misreported.

## Physiological signals (prototype)

Face Mesh landmarks on every frame (detect → crop → mesh, so small DFDC faces are tracked),
blink rate from the Eye Aspect Ratio and pulse from rPPG (POS, 0.7–4 Hz).

| Video | Classifier | Face tracked | Blinks/min | Pulse | SNR |
|---|---|---|---|---|---|
| real_ccfoszqabv | REAL | 100% | 24.0 | 122 BPM | −6.2 dB (not reliable) |
| fake_acqfdwsrhi (from the same source) | FAKE | 100% | 18.0 | 49 BPM | −4.9 dB (not reliable) |
| fake_abofeumbvv | FAKE | – | 0.0 | 76 BPM | −3.9 dB (not reliable) |
| real_atvmxvwyns (dark room, tiny face) | UNCERTAIN | – | 0.0 | 67 BPM | −5.8 dB (not reliable) |

Figure: `figures/pulse_real_vs_fake.png`.

**Limitations.** Blink detection works (clear EAR dips), but looking down also lowers the EAR. On
these 10 s, heavily compressed 1080p clips no pulse estimate reaches SNR ≥ 0 dB, so the app labels
BPM as "not reliable". Physiological signals are therefore shown as supporting evidence and do not yet
change the verdict; fusing them with the visual score is planned after the 40% milestone.

## Manual tests on images outside the datasets

| Input | Truth | Run 2 | Run A (deployed) |
|---|---|---|---|
| Own front-facing portrait photo (not published) | REAL | REAL ✅ (0.000) | **REAL ✅ (0.003)** |
| `AI_Face_Generator_Sample_2.webp`, 520×520, diffusion-style face | FAKE | REAL ❌ (0.000) | **FAKE ✅ (0.986)** |
| Screenshot of an AI face (young man), 488×508 | FAKE | REAL ❌ (0.000) | **FAKE ✅ (0.968)** |
| Screenshot of an AI face (woman), 334×376 | FAKE | REAL ❌ (0.001) | UNCERTAIN ⚠️ (0.633) |
| DFDC demo videos: 2 fake, 1 real (bright) | – | all correct | all correct |
| DFDC real video, dark room, tiny face | REAL | UNCERTAIN (no face) | UNCERTAIN (no face) |

Values in brackets are P(fake). For Run 2's miss on the WebP face, resizing to 256 px, re-saving as
JPEG (q90) and skipping the face crop all left P(fake) at 0.0000, so the miss came from the model, not
from the input pipeline. Tests with frames of a known fake showed that screenshot-style shrinking and
compression alone do not hide a fake from the model (P(fake) 1.00 → 0.97).

**Limitation: cross-generator generalisation.** A detector learns the artefacts of the generators it is
trained on. Run 2 (StyleGAN + face swap only) scored diffusion faces as REAL. Run A fixed this for the
generators added to training, but a generator never seen in training is still caught only partly
(StyleGAN3: 61%). This is a known open problem in deepfake detection: high accuracy on in-distribution
test sets does not carry over to new generators. Next steps: more diverse generators, a frequency-domain
cue, and fixing Run B.
