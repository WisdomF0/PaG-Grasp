# Dense PaG-Grasp final implementation and diagnosis

## Larger scene-disjoint validation follow-up

The next paired-success attempt created a new 300-scene validation split, excluded from the 1,000 development scenes and all three earlier final sets. It has 1,635 prompts and 1,430 strict pairs from 125 scenes. Protected Dense reaches **55.05% single / 26.57% paired** Success@25 there. Twenty-two training-free score/Florence-box rules were checked under a predeclared gate requiring no single-prompt drop and at least +2 paired points with a positive scene-bootstrap lower bound. None passed. Multiple Florence phrase boxes were present in 1,052 prompts, but switching to later boxes reduced both metrics; a conservative first-plus-last prior mix reached 55.35% single / 25.80% paired. The protected checkpoint and inference configuration remain unchanged, and no new final test was evaluated. Exact protocol, candidate tables, box coverage, figures and reproduction commands are in `reports/pair_v3_final.md`.

## Review v2 follow-up: paired success

The follow-up requested in `docs/review/review_v2.md` was completed on the existing development validation split. The protocol and four historical checkpoints were re-audited in `reports/eval_audit.md`; paired marginal rates are in `reports/paired_metrics.json`. One hundred two-prompt panels are indexed at `reports/visualizations_v2/index.json`, with a fixed failure-tag audit in `reports/visual_failures_v2.csv`. Gamma calibration, Florence ROI strength, and fused-score smoothing were scanned without training. The gamma scan left paired success unchanged for every tested setting. The best apparent smoothing gain was one additional passing overlapping pair, with lower single-prompt success.

Same-start, same-order semantic-only continuation compared no pair loss with within-prompt region-rank weights 0.05, 0.1 and 1.0. No pair-loss run improved both validation metrics over its no-pair control. The original checkpoint still gives 46.98% single / 22.45% paired on validation. The no-pair 200-step control and low-weight pair runs gave 45.28% / 22.96%; the stronger 1.0-weight run at step 500 returned to 46.98% / 22.45%. Thus **the submission checkpoint and inference configuration remain unchanged**. No new v2 candidate was evaluated on the prior final test. Full rationale, commands, errors and tables are in `reports/diagnosis.md` and `reports/experiments.csv`.

## Decision and architecture

The final inference model is the protected original `pag_grasp.PaGGraspHeads` Dense checkpoint at `reports/backups/o0_best_original.pt`. It uses frozen Florence-2-large-ft and DINOv2-S/14, a trainable 128×128 visual adapter, Florence-conditioned semantic probability `A_T`, and a language-independent geometry map `Q_g`; top-1 is decoded from `S_T=A_T×Q_g`. `pag_grasp.infer.DensePredictor.predict(image_rgb, prompt)` takes RGB and text only. The main path has no grasp queries, Hungarian matching, Deformable Attention, external grasp decoder, depth input or depth head. The older `d_pag_grasp/` directory is retained solely as a historical experiment.

## Protected baseline and evaluation

The original 5-epoch-schedule O0 checkpoint (selected at epoch 2) is protected; its SHA-256 matches `runs/baseline_1000_nomask/best.pt`. The old 500-scene / 2,686-prompt test yielded 53.83% Success@25 and 28.36% strict pair success with the historical decoder. Correcting a rotated-rectangle legality check changed these to **53.91% / 28.80%** under the same labels and weights. This correction is explained in `reports/evaluation_audit.md`; `reports/dense_reproduction.md` records the provenance. This old set was used for review, not for the new study's checkpoint selection.

The new test set (`runs/dense_depth_final_manifest.jsonl`) has **500 scenes, 2,754 prompts**, and no scenes shared with the 1,000 development scenes or either earlier 500-scene test set. The fixed strict pair set has **2,298 overlapping pairs from 218 scenes**. Both evaluation and independent recomputation use current-prompt positive GT labels, finite-source-valid label filtering, the same canvas transform, rotated IoU >0.25 (or >0.5), and angle error <30° modulo 180°. A prompt passes if **any** valid GT meets both thresholds; a pair passes only when both prompts pass. Overlapping pairs are not independent observations. This is a custom synthetic subset, not the official Grasp-Anything++ test protocol or real robot success.

## Language, masks, fusion, and error diagnosis

The 392 conservative validation pairs from 41 scenes have no duplicate Florence `z_T` condition. Both prompt targets are correctly ranked by the final fused score at their GT centers in 62.5% of pairs, but by the raw semantic logits in only 6.1%; the Florence box prior contributes materially. Forced-center geometry reaches IoU >0.25 on both prompts in 90.3% of pairs. This indicates localization and score ranking are the larger observed bottleneck. The 20 same-image panels in `reports/figures/prompt_pairs/` show original RGB, masks, Florence boxes, semantic maps, `Q_g`, fused maps, GT and predictions. The heuristic per-prompt classification in `reports/dense_error_cases.csv` gives 23 successes, 9 peak/decoder failures, 6 Florence misses, 1 GT-center geometry failure, and 1 cross-prompt score-rank failure; these illustrative samples are not a prevalence estimate. Many nominal part masks coincide for distinct parts, so the selected original model uses zero mask-loss weight. We did not add prompt-swap training on possibly equivalent target regions.

## Training-only depth experiment

`pag_grasp/cache_depth.py` caches offline Depth Anything V2-Base relative-depth pseudo-labels. All 915 train/validation scenes have finite, canvas-aligned targets. A 40-image audit is `runs/dense_depth_audit_40.png`; thin-object edges are sometimes noisy. `pag_grasp/depth.py` supplies a removable 64² depth head with SmoothL1 plus 0.1 spatial-gradient loss. Depth loss reaches the shared visual adapter, while the Florence and DINO backbones remain frozen. The extra head and teacher are absent from inference.

We trained O0 and two O1 weights from the same Dense initialization for **12 scheduled epochs**, using the same manifest, frozen features, data order, batch 8, AdamW 3e-4, seed 42, FP32 and cosine scheduler on an RTX 3090 24 GB. Weight 0.01 produced an initial adapter depth/grasp gradient-norm ratio of about **0.0023%**; weight 4.0 produced **1.03%**. These measurements used training batches, before test evaluation. Each run's checkpoint was selected by validation Success@25, with strict pair success as tie-break. The frozen decision file `reports/dense_final_selection_frozen.json` was written before evaluating the new test set.

| Model (selected epoch) | Val S@25 | Val pair | New-test S@25 | New-test pair | New-test S@50 | mean IoU |
|---|---:|---:|---:|---:|---:|---:|
| Protected O0 (2) | 46.98% | 22.45% | **55.81%** | 24.41% | 30.50% | 0.3072 |
| 12-epoch O0 (6) | **47.55%** | 18.37% | 55.48% | **24.54%** | **34.10%** | **0.3133** |
| O1 depth λ=0.01 (6) | 46.98% | 19.13% | 54.39% | 22.98% | 33.19% | 0.3089 |
| O1 depth λ=4.0 (2) | 46.98% | **22.96%** | **56.03%** | 24.11% | 32.17% | 0.3121 |

The strong-depth run exceeds protected O0 by **0.22 percentage points** in new-test S@25, with a scene-bootstrap 95% interval of **[-1.53, +2.04] points**, while pair success is 0.30 points lower. Against its matched 12-epoch no-depth control, it gains 0.54 points in S@25, with interval **[-1.65, +2.82] points**, and loses 0.44 points in pair success. These intervals include zero; one seed does not establish a depth benefit. The selected strong-depth checkpoint is epoch 2 despite a 12-epoch training schedule: additional epochs did not produce a better validation selection. Validation did not justify replacing the protected O0 under the predeclared rule, so **O0 is the recommended submission checkpoint**. The test result was not used to change that decision.

## Code, commands and artifacts

Core changes: `pag_grasp/model.py` exposes the adapter feature for optional training loss and corrects rotated legality; `pag_grasp/depth.py` implements the auxiliary head/loss; `pag_grasp/train.py` supports depth cache/weight and epoch checkpoints; `pag_grasp/data.py` adds a label-only loader for zero-mask-loss runs; `pag_grasp/evaluate.py` uses that loader; `pag_grasp/infer.py` implements live RGB+text inference; `pag_grasp/cache_depth.py` and `pag_grasp/visualize_depth.py` handle offline targets. `reports/evaluate_dense_series.py`, `reports/compare_dense.py`, and `reports/recompute_metrics.py` provide selection, scene bootstrap, and independent label recomputation. Run configurations/logs are in `runs/dense_long_*/config.json`, `runs/dense_long_*/history.jsonl`, and `runs/dense_long_*.log`. Exact checkpoint hashes are in `reports/checkpoints_manifest.md`.

Representative reproduction commands (from repository root, using `/home/fyh/miniconda3/envs/soct/bin/python` as `$PY`):

```bash
$PY -m pag_grasp.cache_depth --manifest runs/manifest_1000.jsonl --output runs/depth_1000 --device cuda
$PY -m pag_grasp.train --manifest runs/manifest_1000.jsonl --features runs/features_1000 --output runs/dense_long_o0 --epochs 12 --batch-size 8 --mask-weight 0 --save-each-epoch --device cuda
$PY -m pag_grasp.train --manifest runs/manifest_1000.jsonl --features runs/features_1000 --depth-cache runs/depth_1000 --depth-weight 4 --output runs/dense_long_o1_depth4 --epochs 12 --batch-size 8 --mask-weight 0 --save-each-epoch --device cuda
$PY -m pag_grasp.evaluate --manifest runs/dense_depth_final_manifest.jsonl --features runs/dense_depth_final_features --checkpoint reports/backups/o0_best_original.pt --split test --valid-rectangles --output reports/dense_final_original.jsonl --device cuda
$PY -m pag_grasp.infer --checkpoint reports/backups/o0_best_original.pt --image /path/to/image.jpg --prompt 'Take the cup by its handle.'
```

The final comparison is `reports/dense_depth_final_comparison.json`; matched comparison is `reports/dense_depth_matched_comparison.json`; all 11,016 independently rechecked prediction records are in `reports/dense_depth_metrics_recomputed.csv`. The README describes reproduction and the [two-page English draft](../paper_dense/main.pdf) includes the final results. Targeted geometry, depth-gradient, mask-loss, and real prompt-conditioning tests pass. Remaining limits: equivalent part labels, noisy thin-object pseudo-depth, a single training seed, synthetic 2D labels, and uncertainty in the small depth effect. Author name and repository URL in the paper remain placeholders for the owner.
