# Pair v5 decision — 2026-11-25

**Keep the protected original checkpoint, `reports/backups/o0_best_original.pt`.** The single proposed training change was implemented and tested, but none of its four saved checkpoints passed the frozen validation gate. No new final test split was opened.

## Why this change

Pair v4's raw-mask region loss improved pre-ROI bidirectional ranking while reducing actual top-1 grasp success. A broad part mask is not the final grasp target: in the training strict pairs, only 78.8% of pairs have both first GT centers inside their masks. The new `pag_grasp/pair_gt_score_loss.py` replaces broad-mask raw-logit averages with the **maximum actual fused score at any valid GT grasp center**, for both prompts and both target sets. Four softplus terms compare correct and distractor targets within a prompt and correct versus incorrect prompts at a target. This preserves all valid GT centers and uses the same 128-grid coordinate convention as the original training heatmap and evaluator diagnostics. It is a training-only loss; no new network or inference operation was added.

Florence-2, DINOv2, the Shared Adapter and Geometry Head remained frozen. Only the existing Semantic Head trained. The first Florence phrase box, alpha=0.5, original legal top-1 decoder, evaluator, strict pair miner and validation gate remained unchanged. Mask and depth auxiliary weights were zero. An audit on 16 distinct **training** scenes found an unweighted pair/grasp semantic-gradient norm ratio of median 0.1044, so coefficient **1.0** was fixed before validation (about 10.4% median initial contribution). The decision and gate were recorded in `design_and_gate.md`. No coefficient sweep was performed.

## Data and run

The candidate B1 and already completed no-pair-loss control both start from the protected checkpoint, use seed 42, scene-balanced 25% pair steps, AdamW 1e-5, 4,400 steps, 1,100 valid pair steps and 3,300 ordinary steps. They use only the 4,430-prompt original training split and the same strict pair sampler. The training manifest SHA-256 is `3ce6a8a22d36d5b9356d5908b84ec22cf616cbd0d9a8715080f89669d3a0506d`. The validation manifest SHA-256 is `f3593b1da76212e8cbf284bd57b0dc10bae594c13b6c6a17c5a2c9ba95384d70`; its 300 scenes, 1,635 prompts and 1,430 strict pairs are scene-disjoint from training. The run config and per-step training log are in `train_run_b1/`; repository HEAD recorded in its config is `2ca49a9fed44ae4812a5791b7a03b80e7ac0bf2b` (workspace has uncommitted work). The 10 Adapter and six Geometry state tensors in B1 exactly equal the protected checkpoint (`frozen_parameter_audit.json`).

## Frozen validation

The original evaluator and 3,000-draw scene-clustered paired bootstrap were used. The gate requires **single ≥55.05%, strict pair ≥28.57%, and pair-delta 95% CI lower bound >0**. All four B1 checkpoints and matched control checkpoints are in `candidates.csv`, with predictions, hashes, raw rankings and bootstrap intervals. The per-run selected checkpoint is step 2,200 for both B1 and control.

| Model | Single Success@25 | Strict pair Success@25 | Pair Δ vs O0 | Scene 95% CI | Raw bidirectional rank | Gate |
|---|---:|---:|---:|---:|---:|---|
| Protected O0 | 900/1635 = **55.05%** | 380/1430 = **26.57%** | — | — | 8.39% | Reference |
| Matched control, step 2200 | 905/1635 = 55.35% | 382/1430 = 26.71% | +0.14 pp | [-3.63, +4.15] pp | 9.79% | Fail |
| B1, step 2200 | 903/1635 = 55.23% | 382/1430 = 26.71% | +0.14 pp | [-3.63, +4.15] pp | 10.00% | Fail |

B1 changes 24/1,635 predicted top-1 rectangles relative to the matched control. All 1,430 strict-pair success/failure states remain the same; two single-prompt successes become failures. Consequently B1 versus control is **0.00 pp** for pair success (scene CI [0, 0] pp) and **-0.12 pp** for single success (`b1_vs_control_scene_ci.json`, `case_transitions.json`). At steps 1,100, 3,300 and 4,400, B1 strict-pair success is 26.50%, 25.80% and 25.87%, respectively. Its raw bidirectional rank rises from 9.44% to 11.96% across four checkpoints without meeting the final-success gate.

At the selected B1 checkpoint, 1,637/2,860 paired prompt occurrences have a predicted center inside the current target mask, 331 inside the other target mask, and 892 inside neither (`b1_prediction_mask_summary.json`). These are localization diagnostics, not grasp-success labels. The previous protected O0 counts were 1,662 / 330 / 868. B1 does not resolve the Florence first-box misses or the final legal-peak selection issue. The model-selection validation has also been used in earlier experiments, so this study supports only a development-validation conclusion, not an unbiased test claim.

The proposed loss remains a surrogate: it scores labels at GT **centers** and does not check whether the predicted rectangle at a selected center passes rotated IoU, angle and legal-canvas constraints. The official evaluator alone determines Success@25. This gap and the low first-box coverage limit what the negative result says about other possible training designs.

The source change is retained as an **experimental, opt-in training objective** via `pag_grasp.train_pair_v4 --pair-objective gt_fused_score`; the default stays the original `mask_raw` objective, and normal inference still loads the protected checkpoint. All new reports and records are under `docs/logs/pair_v5/`.
