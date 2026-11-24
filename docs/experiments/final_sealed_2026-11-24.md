# Locked method and new scene-disjoint test, 2026-11-24

## Method lock before test

All architecture, hyperparameters, checkpoint choice, and decoding rules were selected using the original 1,000-scene development manifest and its validation split. See `pair_diagnosis_2026-11-24.md`. The final method is the Stage 1 PaG-Grasp checkpoint without mask loss or Stage 2 continuation, plus the validation-selected legal-rectangle decoder (`min width 20`, `min height 5`, rectangle inside image). Prompt-Swap and raw-map supervision were rejected before creating the new test manifest because they failed to preserve validation single-prompt success. No method setting was changed after viewing the new test results.

A new manifest was then built with salt `final-2026-11-24` from 500 scenes excluded from the entire 1,000-scene development manifest. It contains 2,667 prompts. The final test pair filter is the locked strict rule: different object IDs and text, mask IoU<0.1, all positive-center cross distances >=28 pixels, and maximum cross-prompt GT rotated IoU<0.1. It yields 2,229 pairs from 209 scenes. Pairs are correlated within scenes.

All rows below use the same frozen feature cache, GT filtering, rotated IoU evaluator, angle threshold, and legal-rectangle decoding. Success@25 requires IoU>0.25 and angle error<30 degrees modulo 180 degrees against any positive GT. Pair success requires both prompts to succeed.

| Variant | Mean IoU | Success@25 | Pair success@25 | Checkpoint |
|---|---:|---:|---:|---|
| **PaG-Grasp, no mask, selected** | **0.304** | **55.8%** (1488/2667) | 29.6% (660/2229) | `runs/baseline_1000_nomask/best.pt` |
| Weak object-mask supervision | 0.301 | 55.5% (1479/2667) | **30.5%** (680/2229) | `runs/baseline_1000_mask/best.pt` |
| Stage 2 continuation, no ranking | 0.306 | 54.8% (1462/2667) | 28.8% (642/2229) | `runs/continue_strict_val/last.pt` |
| Stage 2 strict Prompt-Swap | 0.303 | 53.8% (1436/2667) | 27.2% (606/2229) | `runs/swap_strict_val/last.pt` |
| Stage 2 swap + raw-map supervision | 0.308 | 54.5% (1454/2667) | 28.2% (628/2229) | `runs/swap_raw_strict_val/last.pt` |
| Language-blind model, trained from scratch | 0.229 | 41.2% (1100/2667) | 0.3% (6/2229) | `runs/baseline_1000_blind/best.pt` |

For success@25 differences against the selected model, a scene-cluster bootstrap with 2,000 resamples gives 95% intervals in percentage points: weak mask −0.34 [−1.66, 0.86], Stage 2 continuation −0.97 [−3.35, 1.35], strict swap −1.95 [−4.31, 0.54], swap + raw −1.27 [−3.55, 0.96]. These intervals cover zero, so the variant differences are not established as improvements. The language-blind control demonstrates material prompt dependence, especially on paired success. The selected model exceeds it by 14.55 percentage points on single-prompt success; a 2,000-resample scene-cluster bootstrap gives 95% CI [10.62, 18.08] points.

The test is new relative to the development subsets but remains a custom subset of a synthetic dataset, not an official split or external-method benchmark. Florence first-box grounding, object-level masks, correlated prompt pairs, and one angle per output cell remain limitations. Generated features, predictions, and checkpoints are under gitignored `runs/`. The two-page paper source is in `paper/main.tex` and requires the author's name and public repository URL before submission.
