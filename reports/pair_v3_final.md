# Larger validation study: Florence fallback and Dense peak selection

## Decision

**Retain the protected original Dense checkpoint** `reports/backups/o0_best_original.pt`, its first Florence phrase box, `alpha=0.5`, and original top-1 Dense decoder. None of the 22 evaluated score/box rules improved strict paired success while maintaining single-prompt Success@25 on the new validation set. No new final test split was created or evaluated because no candidate passed the predeclared validation gate.

## Split, protocol, and baseline

The new validation manifest `runs/pair_v3_validation_manifest.jsonl` contains 300 scenes and 1,635 prompts. Its SHA-256 is `f3593b1da76212e8cbf284bd57b0dc10bae594c13b6c6a17c5a2c9ba95384d70`. It has zero scene overlap with the original 1,000-scene development manifest and all three prior 500-scene test manifests. The strict pair miner, unchanged from earlier studies, finds 1,430 pairs from 125 scenes; it requires different object IDs, mask IoU<0.1, cross-GT center separation≥28 pixels and maximum cross-GT rotated IoU<0.1. Frozen split and selection requirements are recorded in `reports/pair_v3_protocol_frozen.json`. The extra Florence box rules were logged as exploratory amendments in `reports/pair_v3b_florence_box_protocol.json` and `reports/pair_v3c_box_combination_protocol.json` before each respective evaluation.

Independent `pag_grasp.evaluate` gives the protected model **55.05%** single-prompt Success@25 (900/1,635) and **26.57%** strict pair success (380/1,430). The candidate evaluator's baseline and the first-box evaluator both reproduce all 1,635 saved rectangles exactly. The same rotated IoU>0.25, angle<30° modulo 180°, any-valid-GT, and corrected legality decoder are used for every rule. Pair marginals are `p_A=50.42%`, `p_B=51.96%`, `p_AB=26.57%`; the independent-product reference is 26.20%. Predicted centers are within 10 source pixels in 23.22% of strict pairs. The bootstrap samples scenes, not overlapping pairs independently.

## Main diagnosis

`reports/pair_v3_diagnostics.jsonl` and `reports/pair_v3_diagnostics.log` show that both Florence first boxes cover the selected GT centers in 53.36% of strict pairs; both raw pre-ROI prompt maps rank the correct prompt higher at its GT center in only 8.39%; fused score maps do so in 65.52%. Forced-GT-center geometry reaches rotated IoU>0.25 for both prompts in 94.34% of pairs. Thus the learned pre-ROI language signal and target/peak choice remain the main observed limitations, whereas local geometry at annotated centers is usually adequate. The 100 earlier same-image panels in `reports/visualizations_v2/` remain available; 18 new first-versus-later-box panels per rule are in `reports/visualizations_v3_box_mix/` and `reports/visualizations_v3_last_box/`. These are diagnostic samples, not a prevalence estimate.

## Candidate results

The first candidate family changed only inference score selection. A truth-free fallback trigger compared the pre-ROI `sigmoid(raw_logit)×Q_g` maximum outside versus inside the supplied Florence box, then reduced box strength to 0.1 or 0.25. Orientation-coherence reranking and local quality pooling tested peak robustness. Their complete validation predictions and summary are in `runs/pair_v3_candidates/`. The least disruptive fallback (`alpha=0.25`, outside/inside ratio>2) triggered on 51 prompts, changed 23 rectangles, rescued **zero** successes and harmed six. It reached 54.68% single / 25.73% pair. All geometry-coherence and local-quality variants left paired success at the baseline 26.57%; none raised it.

Inspection of cached Florence generation strings revealed multiple labeled boxes in **1,052/1,635** prompts, although the original feature cache retained only the first. `pag_grasp.parse_florence_boxes` parses all boxes from the saved generation without rerunning the teacher; its first parsed box matches the cache for all prompts. On the 2,860 prompt occurrences in strict pairs, the first box covers the miner's first valid GT center in 72.38%, the last box in 61.82%, the union of boxes sharing the final phrase label in 68.08%, and either first or last in 81.12%. These are first-center coverage rates, not full multi-GT success rates. The last box can identify a requested part, but is not reliably better overall.

| Florence prior rule | Single S@25 | Strict pair S@25 | Rescued / harmed prompts |
|---|---:|---:|---:|
| First box (protected baseline) | **55.05%** | **26.57%** | — |
| Last box | 52.48% | 22.17% | 146 / 188 |
| Max prior for final label's boxes | 52.48% | 21.61% | 104 / 146 |
| Max(first, 0.5×last-box prior) | 55.35% | 25.80% | 17 / 12 |
| Max(first, 1.0×last-box prior) | 55.11% | 23.29% | 50 / 49 |
| Max(first, 0.5×last-label prior) | 55.23% | 25.24% | 17 / 14 |
| Max(first, 1.0×last-label prior) | 55.11% | 23.15% | 55 / 54 |

The most conservative box mix gains +0.31 percentage points in single Success@25 but loses 0.77 points in strict paired success. A 3,000-draw scene-bootstrap interval for the pair difference is **[-2.41,+0.73] percentage points**; for single success it is **[-0.55,+1.28] points**. The fallback's pair difference is -0.84 points, interval [-2.80,0.00]. Full tables and per-prompt records are `runs/pair_v3_box_rules_combined/summary.csv`, `reports/pair_v3_best_box_mix_ci.json`, and `reports/pair_v3_fallback_ci.json`.

The frozen gate required single Success@25 at least baseline and pair success at least +2 points with positive scene-bootstrap lower bound. `reports/pair_v3_selection.json` applies the gate across 22 result rows and selects **protected_original_dense**; zero candidates even reached the pre-bootstrap threshold. The exploratory box-rule amendments do not change that outcome. The old test results (55.81% / 24.41%) remain historical facts about the protected checkpoint, not newly measured v3 results.

## Reproduction

Run from the repository root with `/home/fyh/miniconda3/envs/soct/bin/python` as `$PY` on an RTX 3090 24 GB. The manifest, feature cache and pairs are already saved under `runs/`.

```bash
$PY -m pag_grasp.final_split --development-manifest runs/manifest_1000.jsonl --exclude-manifest runs/final_test_manifest.jsonl --exclude-manifest runs/dpag_final_manifest.jsonl --exclude-manifest runs/dense_depth_final_manifest.jsonl --split val --salt pair-improvement-validation-2026-11-25 --scenes 300 --output runs/pair_v3_validation_manifest.jsonl
$PY -m pag_grasp.features --manifest runs/pair_v3_validation_manifest.jsonl --output runs/pair_v3_validation_features --device cuda
$PY -m pag_grasp.pairs --manifest runs/pair_v3_validation_manifest.jsonl --split val --output runs/pair_v3_validation_pairs.jsonl
$PY -m pag_grasp.evaluate --manifest runs/pair_v3_validation_manifest.jsonl --features runs/pair_v3_validation_features --checkpoint reports/backups/o0_best_original.pt --split val --valid-rectangles --output reports/pair_v3_baseline_val.jsonl --device cuda
$PY -m pag_grasp.evaluate_pair_v3_candidates --output runs/pair_v3_candidates
$PY -m pag_grasp.parse_florence_boxes
$PY -m pag_grasp.evaluate_florence_box_rules --output runs/pair_v3_box_rules_combined
$PY -m reports.select_pair_v3
```

The Florence/DINO weights, Dense checkpoint, geometry head, success metric and original inference implementation were not changed. New code is limited to split support, cached-box parsing, candidate evaluators, selection audit and visualizations. A direct first-box or baseline evaluation is numerically identical to the original evaluator; targeted tests cover uniform-ROI fallback and grouped later boxes. The limitation is that a first-center coverage or validation-only heuristic cannot establish real robot grasp improvement. The evidence suggests future work would need stronger prompt-to-part supervision or a better grounding signal rather than further scalar calibration of the current maps.
