# Pair v4 decision — 2026-11-25

## Decision

**Keep `reports/backups/o0_best_original.pt` for inference.** None of the 12 new checkpoints passes the pre-existing validation gate: single Success@25 ≥55.05%, strict paired Success@25 ≥28.57% (baseline +2 points), and scene-clustered paired bootstrap 95% lower bound >0. Do not open a new test split for this rejected method. The original checkpoint SHA-256 is `3fc157343bbde3e69afc8faa901ece0a12120466199b6bdce276ac1dfa2437f7`.

## Protocol and implementation

The protected Dense architecture, first Florence phrase box, `alpha=0.5`, original legal-rectangle decoder, any-valid-GT IoU>0.25 and periodic angle<30° evaluator, and strict pair miner were unchanged. Florence-2 and DINOv2 remained frozen, as did the Shared Visual Adapter and Geometry Head; only the existing Dense Semantic Head (`part.film`, `part.net`) was updated. The added `pag_grasp/pair_region_loss.py` computes a symmetric four-term pair ranking on **pre-ROI raw logits**, averaged over non-overlapping real masks. Empty, overlapping or invalid pairs are skipped. It replaces, rather than stacks with, the existing inactive prompt-swap loss. Mask and depth coefficients stayed zero; inference has no depth input or new decoder.

The 4,430 training prompts and 3,432 strict training pairs came only from `runs/manifest_1000.jsonl`'s train split (816 scenes; SHA-256 `3ce6a8a22d36d5b9356d5908b84ec22cf616cbd0d9a8715080f89669d3a0506d`). Training pairs cover 314 scenes. This split has no scene intersection with the 300-scene v3 validation or the three historical test subsets. The fixed validation manifest SHA-256 is `f3593b1da76212e8cbf284bd57b0dc10bae594c13b6c6a17c5a2c9ba95384d70`; it has 1,635 prompts and 1,430 strict pairs from 125 scenes. No validation example entered training. Repository HEAD at experiment start was `2ca49a9fed44ae4812a5791b7a03b80e7ac0bf2b`, with uncommitted workspace changes; all new run configurations capture that HEAD and source paths. The paired comparison resamples whole scenes with seed 42 and 3,000 draws.

Control and A1 started from the same protected checkpoint, used seed 42, 4,400 steps (approximately 2 effective prompt epochs), 25% scene-balanced pair steps, AdamW at 1e-5 and checkpoints every 1,100 steps. The control has pair coefficient 0; A1 has coefficient 0.1. A1's pair gradient was only 0.38% of the grasp gradient at the median of eight training pairs. The **single** gradient-scale correction A2 set coefficient 10 (median initial ratio ≈38%) with every other setting and the validation gate fixed; the written rationale preceded training in `weight_adjustment_decision.md`. Each run executed 1,100 valid pair steps and 3,300 ordinary steps. `frozen_parameter_audit.json` confirms exact adapter/geometry state equality with the protected checkpoint.

## Reproduced baseline and diagnosis

The original evaluator reproduced all 1,635 prior rectangles exactly: **900/1,635 = 55.05%** single and **380/1,430 = 26.57%** strict pair. The independent map audit reproduced **120/1,430 = 8.39%** pre-ROI raw bidirectional ranking, **65.52%** fused ranking, **763/1,430 = 53.36%** first-box dual GT-center coverage, and **94.34%** forced-GT-center geometry IoU oracle. The oracle is not real top-1 grasp success. In 667 pairs where at least one first box misses its selected GT center, baseline pair success is only 13/667 = 1.95%; in 763 pairs where both boxes hit it is 367/763 = 48.10%. Raw and fused values use the same GT cells but different score transforms. The cached prompt conditions and raw maps differ, their permutation is exact, and gradients reach the Semantic Head. See `audit.md`, `diagnostics.md`, `prompt_condition_audit.json`, `loss_gradient_audit.json`, `raw_vs_fused_metrics.json`, and the 30 overlays in `visualizations/`.

The paired masks are imperfect grasp supervision. Across the training pairs, 78.8% have both first valid GT centers inside their respective masks (92.7% when any valid GT center is allowed); the corresponding validation rates are 74.3% and 90.2%. Region ranking can improve mask response without fixing the final valid grasp peak. This is a plausible explanation, not a verified sole cause.

## Validation results

All figures below use the **unchanged original evaluator**. The selected checkpoint for each run is the best among its four saved steps under the frozen gate and then pair/single success; all failed the gate. The full 12-row record, including hashes, all checkpoints, predictions, raw ranking and scene CIs, is `candidates.csv`.

| Run | Pair coefficient | Step | Single success | Strict pair success | Pair Δ vs baseline | Scene 95% CI for Δ | Raw rank | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Protected O0 | — | — | 900/1635 = **55.05%** | 380/1430 = **26.57%** | — | — | 8.39% | Reference |
| Matched control | 0 | 2200 | 905/1635 = 55.35% | 382/1430 = 26.71% | +0.14 pp | [-3.63, +4.15] pp | 9.79% | Fail |
| A1 | 0.1 | 2200 | 904/1635 = 55.29% | 382/1430 = 26.71% | +0.14 pp | [-3.63, +4.15] pp | 9.65% | Fail |
| A2 | 10 | 3300 | 894/1635 = 54.68% | 359/1430 = 25.10% | -1.47 pp | [-5.11, +2.35] pp | 16.08% | Fail |

A1 has **0 pp** pair difference from its matched control at the selected step and a -0.06 pp single difference. A2 has **-1.61 pp** pair difference from the selected control; scene-bootstrap 95% CI **[-3.59, -0.08] pp** (`a2_vs_control_scene_ci.json`). At A2's later 4,400-step point, raw ranking reaches 20.21%, yet pair success falls to 24.83%. The intermediate raw ranking proxy and final score-map peak therefore move in different directions under this training objective. Florence box coverage and frozen geometry oracle stay essentially unchanged.

Against O0, A2 converts 21 previously failed strict pairs to successes but loses 42 formerly successful pairs; the control gains 33 and loses 31. A2 gains 18 single prompts and loses 24. In the 763 both-box-hit pairs A2 gains 21 and loses 35; in the 667 some-box-miss pairs it gains 0 and loses 7. These pairs overlap within scenes; their counts are descriptive, and the CI uses scenes as units. `case_transitions.json` has all transitions, while `case_figures_baseline/` and `case_figures_a2/` give four matched real examples (new pair success, lost pair success, stable success, stable failure) with RGB, masks, all displayed GT rectangles, Florence box, semantic map, geometry quality, final score and predictions.

For localization diagnostics, A2's predicted center lands in the current prompt's mask on 1,645/2,860 strict-pair prompt occurrences, the other target's mask on 317, and neither on 898 (`a2_prediction_mask_summary.json`). O0's corresponding counts are 1,662 / 330 / 868 (`prediction_mask_summary.json`). In the 667 first-box-miss pairs, A2 succeeds on 6 versus O0's 13. This supports the observed gap between better **average raw region ranking** and worse **top-1 legal grasp placement**. Mask membership alone is not a grasp-success label; angle/size and valid-GT matching remain in the official metric.

## Limits and handoff

The v3 validation set has already guided earlier inference-rule development and this one recorded coefficient correction, so these are development-validation findings, not an unbiased final test estimate. The semantic map response average over a broad supplied mask is not equivalent to selecting a legal high-IoU grasp. Existing Florence first-box misses remain a major bottleneck. P3's extra patch-text residual head was not started: P2 raised a proxy metric but worsened the actual success measure, and the frozen gate rejects every P2 checkpoint. The original two-page paper and prior test results remain historical; no improved v4 claim is warranted.

To reproduce the accepted prediction path, use `pag_grasp.infer.DensePredictor` with `reports/backups/o0_best_original.pt`. To reproduce this study, use `pag_grasp.train_pair_v4` with the three run configs in `train_run_{control,a1,a2}/config.json`, then `pag_grasp.evaluate_pair_v4_runs` and `pag_grasp.diagnose_pair_grounding`. All new reports, predictions, checkpoints and visual records are under `docs/logs/pair_v4/`.
