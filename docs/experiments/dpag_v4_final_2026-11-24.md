# D-PaG-Grasp v4: final experiment record (2026-11-24)

## Protocol

Implemented the frozen-backbone v4 design in `d_pag_grasp/`. Florence-2-large-ft and DINOv2-S/14 features are cached without fine-tuning. The query decoder has 16 queries, two four-head/four-point sampling layers, and iterative pose refinement. E0 disables learned sampling offsets; E1 enables them; E2 adds a Depth Anything V2-Base pseudo-depth target and training-only auxiliary head. All three runs use the same 4,430 training prompts, 530 validation prompts, initialization seed 42, batch size 8, AdamW learning rate 3e-4, 2,000 steps, and FP32. Best checkpoints are chosen by validation loss within each run.

The v4 candidate was selected before evaluating a new test set. The set excludes all 1,000 development scenes and all scenes in the previous 500-scene test subset; its 500 scenes contain 2,686 prompts. This is a custom subset of Grasp-Anything++, not the official test set. Success@25 requires rotated IoU >0.25 with any valid GT and orientation error <30 degrees modulo 180 degrees. Pair success requires both prompts to pass in a conservatively screened same-scene pair: distinct object IDs and text, mask IoU <0.1, minimum GT-center distance >=28 source pixels, and maximum cross-prompt GT grasp IoU <0.1.

## Development validation and method choice

| Model | Success@25 | Success@50 | mean IoU | Pair success (392 pairs / 41 scenes) |
|---|---:|---:|---:|---:|
| E0 fixed sampling | 41.3% | 28.9% | 0.258 | 7.4% |
| E1 deformable sampling | 43.0% | 25.5% | 0.246 | 9.9% |
| E2 E1 + depth auxiliary | 43.4% | 26.2% | 0.255 | 4.1% |
| Previous dense-head PaG-Grasp, corrected decoder | 47.0% | 27.2% | 0.263 | 22.4% |

E1 was chosen as the v4 candidate. E2's two additional single-prompt successes did not compensate for its large paired decline. Pair rows share scenes and prompts; the 392 pairs are not independent observations.

## New held-out test

| Model | Success@25 | Success@50 | mean IoU | Pair success (2,059 pairs / 205 scenes) |
|---|---:|---:|---:|---:|
| E0 fixed sampling | 45.9% | 29.2% | 0.270 | 14.6% |
| E1 deformable sampling | 46.2% | 28.0% | 0.267 | 9.9% |
| E2 E1 + depth auxiliary | 44.7% | 27.0% | 0.262 | 12.7% |
| Previous dense-head PaG-Grasp, corrected decoder | **53.9%** | 28.1% | **0.294** | **28.8%** |

The prior model is a historical reference, not an equal-step ablation. The E1 minus E0 Success@25 difference is +0.3 percentage points; a 2,000-resample bootstrap over test scenes gives a 95% interval of [-2.8, +3.5] points. Thus the dynamic sampling effect is not reliably positive. E2 loses 1.5 points versus E1 in the main test metric. The prior dense-head model remains the practical recommendation on this data. Test outcomes were not used to switch the v4 selection from E1 to E0. A subsequent audit corrected the old decoder's rotated-rectangle validity check; the historical old-model output was 53.8% / 28.4%, and the corrected result above is 53.9% / 28.8%. See `reports/evaluation_audit.md` for the preserved checkpoint, old predictions, and exact recalculation.

## Checks and artifacts

- `runs/dpag_e{0,1,2}/best.pt`: selected equal-step checkpoints; `runs/dpag_e2/depth_head_train_only.pt` stores the auxiliary head separately. The E2 inference checkpoint has no depth-head weights.
- `runs/depth_1000/`: 915 valid scene-wise relative-depth pseudo-labels for development training and validation. Depth is never supplied to the grasp decoder or at inference.
- `runs/dpag_final_manifest.jsonl`, `runs/dpag_final_pairs.jsonl`, `runs/dpag_final_summary.json`: disjoint test rows, pair audit, and exact metrics.
- `runs/dpag_visualizations/paired_comparison.png`: same image and two prompts; yellow Florence box, green closest GT grasp, red prediction, cyan/magenta layer sampling sites. In this example E1 handles both prompts while E2 moves the second prediction onto the other object.
- Live `DPaGPredictor.predict(image_rgb, prompt)` matched the cached first-validation prediction within 0.001 source pixels and returns a six-value tuple without a depth input.
- `paper_v4/main.pdf` contains the two-page English technical report. Author name and repository URL remain placeholders pending the owner's details.

The pseudo-depth is only relative and not calibrated 3D distance. The [Depth Anything V2-Base model](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf) is licensed CC-BY-NC-4.0; its weights are not part of this repository. The split and geometric metric do not establish real robot grasp success.
