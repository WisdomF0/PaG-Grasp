# Evaluation and repository audit

## Protected reference and source state

- Repository HEAD at audit: `2ca49a9fed44ae4812a5791b7a03b80e7ac0bf2b`; the v4 implementation and this review were uncommitted when audited.
- GPU: NVIDIA GeForce RTX 3090, 24 GiB. `soct` Python: `/home/fyh/miniconda3/envs/soct/bin/python`.
- Original Dense checkpoint copied without modification to `reports/backups/o0_best_original.pt`; SHA-256 `3fc157343bbde3e69afc8faa901ece0a12120466199b6bdce276ac1dfa2437f7` matches `runs/baseline_1000_nomask/best.pt`. Original new-test predictions are backed up at `reports/backups/o0_final_original.jsonl` (SHA-256 `6097484fa60f0f5492e16a4b340139df04c0306a7e4ecf3ffa2460852eaa5ae3`). Full mapping and four checkpoint hashes are in `reports/checkpoint_manifest.json`.

## Actual model and training differences

| Item | O0 Dense | E0/E1 query | E2 query + depth |
|---|---|---|---|
| Trainable spatial representation | 384→128 channels, 32²→128² adapter | 384→128 channels, 32²→64² adapter | Same as E1 |
| Prompt conditioning | Florence `z_T` FiLM in Part Head, soft box prior in part score | `z_T` in 16 Query embeddings, 12 ROI anchors + 4 global | Same as E1 |
| Geometry | Dense `Q_g`, `(sin2θ,cos2θ)`, width/height maps | 16 iterative poses, two layers | Same as E1 |
| Supervision | Multi-center heatmap + grasp regression; **mask weight 0**, no Prompt-Swap in selected O0 | Hungarian pose/confidence matching; no mask/swap | Same plus auxiliary relative depth |
| Sampling | Dense grid | E0 fixed; E1 learned offsets | Learned offsets |
| Training budget | Five epochs scheduled; checkpoint at epoch 2 | 2,000 steps scheduled; E0/E1 checkpoint at step 2,000 | 2,000 steps scheduled; checkpoint at step 1,500 |
| Optimizer/seed/batch | AdamW 3e-4 / 42 / 8 | AdamW 3e-4 / 42 / 8 | Same |

All four load the same frozen Florence-2-large-ft and DINOv2-S/14 feature caches. The O0 versus E0/E1 comparison changes adapter resolution, prediction structure, losses, and effective checkpoint training time, so it is **a historical architecture comparison rather than a single-variable ablation**. E0 versus E1 and E1 versus E2 are the intended v4 ablations, with the caveat that E2's selected checkpoint is earlier.

## Data and labels

- Development manifest: 5,402 prompts in 1,000 scenes: train 4,430 / 816 scenes; validation 530 / 99 scenes; internal old test 442 / 85 scenes. Scene IDs do not cross splits.
- New v4 test manifest: 2,686 prompts in 500 scenes. It shares no scene with development or the previous 500-scene final set. All audited source images are 416×416, so the v4 loader's hardcoded 416-pixel validity check agrees with O0's actual-image-size check on these sets.
- Both loaders read the same positive label tensor as `[quality, x, y, w, h, theta_degrees]`; they filter finite labels, source width ≥20, height ≥5, and center inside the image. Both use the same 448×448 canvas transform. Theta is converted from degrees to radians without sign inversion; visual overlays agree with the label orientation.
- The shared metric compares the prediction with **any** valid GT of the current prompt: rotated IoU >0.25 and π-periodic angle error <30°; Success@50 uses IoU >0.5 with the same angle rule. Pair success means both named prompts pass. Test pairs are the unchanged 2,059 conservative pairs from 205 scenes; overlapping pairs are not independent.

## Decoder inconsistency found and repaired

`pag_grasp.model.decode_top1` checked whether a rotated candidate lay inside the canvas by using `|sin(2θ)|` and `|cos(2θ)|` as rectangle-axis factors. A rotated rectangle requires `|sinθ|` and `|cosθ|`. The query decoder already used the latter. The old Dense decoder has now been corrected, and a synthetic 90° edge case is covered in `tests/test_grasp_geometry.py`. The checkpoint and original predictions remain intact.

| O0 prediction protocol | Test Success@25 | Success@50 | mean IoU | strict pair |
|---|---:|---:|---:|---:|
| Historical decoder | 53.83% | 28.26% | 0.29425 | 28.36% |
| Corrected decoder | **53.91%** | 28.11% | 0.29390 | **28.80%** |

The fix changes decoded predictions for some samples; it does not explain the 7–9 point gap between O0 and v4. Corrected O0 validation Success@25 is 46.98% (historical 45.47%).

On the new test set, 330/2,686 decoded rectangles change under the corrected legality test. Five prompts change from failure to success and three from success to failure, for a net gain of two prompts; the pair metric moves more because one prompt can participate in multiple overlapping pairs.

`reports/recompute_metrics.py` independently re-read all 2,686 test labels and all four prediction files using one metric function. It verified identical key, scene, and prompt sets; the existing per-sample success/IoU fields matched. Sample-level results are `reports/metrics_recomputed.csv` (10,744 rows). Corrected summary and scene-bootstrap intervals are in `reports/metrics_summary_corrected.json`.

| Model | Test Success@25 | Success@50 | mean IoU | strict pair |
|---|---:|---:|---:|---:|
| O0 corrected | **53.91%** | 28.11% | **0.29390** | **28.80%** |
| E0 | 45.90% | **29.15%** | 0.26988 | 14.62% |
| E1 | 46.20% | 28.00% | 0.26740 | 9.91% |
| E2 | 44.68% | 26.95% | 0.26154 | 12.72% |

This remains a custom 2D benchmark subset and does not measure robot grasp execution. The corrected O0 number supersedes the v4 report's old 53.8% / 28.4% on this specific test set; the original historical record is preserved for traceability.
