# Results – 40% milestone

Model: EfficientNet-B0 (ImageNet-pretrained, timm), 1 logit = P(fake), 224×224 face crops (MTCNN,
20% margin). Trained on Kaggle (2×T4), 5 epochs, AdamW + OneCycle, AMP, best checkpoint by val AUC.
Splits are fixed (seed 42). DFDC is split **by original video** so a fake and its source never sit in
different splits.

## Test-set metrics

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
3-video smoke subset and are only indicative. Run 2 is the deployed model (`models/image_model.pt`).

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

Measured on the run-2 validation set (images + DFDC frames). We keep 0.30 / 0.70: abstaining on 3% of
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

| Input | Truth | Result | P(fake) | Quality |
|---|---|---|---|---|
| Own front-facing portrait photo (not published) | REAL | **REAL** ✅ | 0.0001 | 1.00 |
| `AI_Face_Generator_Sample_2.webp`, 520×520, likely a diffusion-model face | FAKE | **REAL** ❌ | 0.000003 | 1.00 |

To rule out preprocessing, the missed fake was also scored after resizing it to 256 px (the 140k image
size), after re-saving it as JPEG (q90), and without the face crop. P(fake) stayed at 0.0000 every
time. The miss comes from the model, not from the input pipeline.

**Limitation: cross-generator generalisation.** The detector learned the artefacts of the generators
it was trained on: StyleGAN faces (140k) and DFDC face swaps. A face from an unseen generator family
(diffusion) shows none of those artefacts and is confidently scored REAL. This is a known open problem
in deepfake detection. High accuracy on in-distribution test sets (AUC 0.996) does not carry over to
new generators. The fix (more diverse training data, a held-out "unseen generator" benchmark, and a
frequency-domain cue) is planned for the next phase.
