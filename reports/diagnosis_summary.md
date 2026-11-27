# Review v1 diagnosis and decision

## 1. Repository and fair comparison

The original Dense O0 checkpoint, all three v4 checkpoints, configs, feature caches, manifests, and prediction files are present. Their paths, selected training step/epoch, hashes, and exact run arguments are in `checkpoint_manifest.json`. O0's checkpoint and historical test predictions were backed up unchanged in `reports/backups/`. Train/validation/new-test scenes are disjoint; all 1,500 audited development/new-test images are 416×416. `metrics_recomputed.csv` uses identical keys, labels, IoU/angle thresholds, and prompt pairs for O0/E0/E1/E2. The previous O0 validity check used double-angle factors for a single-angle rotated extent; this was corrected in `pag_grasp/model.py`, and O0 was re-evaluated. See `evaluation_audit.md`.

| Model | Validation S@25 | New-test S@25 | New-test pair | Interpretation |
|---|---:|---:|---:|---|
| O0 Dense, corrected decoder | **46.98%** | **53.91%** | **28.80%** | Recommended checkpoint |
| E0 fixed Query sampling | 41.32% | 45.90% | 14.62% | v4 control |
| E1 dynamic Query sampling | 43.02% | 46.20% | 9.91% | v4 selected on validation |
| E2 E1 + training-only depth | 43.40% | 44.68% | 12.72% | v4 depth ablation |
| E3 Dense→Deformable Refine | N/A | N/A | N/A | Not trained; diagnosis did not support prioritizing local geometry refinement |

O0 has a different architecture and effective checkpoint training budget from v4, so O0 versus E0 is not a one-variable ablation. The test is a custom 2D subset, not the official benchmark or robot execution.

## 2. Zero-retraining diagnostics

- **Language conditions:** On 392 strict same-image validation pairs from 41 scenes, no Florence feature cache is exactly duplicated. Median cosine is 0.921; O0's top-1 centers separate by a median 146.6 source pixels versus E1's 65.7. This is a distributional observation, not a per-pair semantic correctness test. Twenty distinct-scene panels are at `reports/figures/prompt_pairs/`; see `prompt_sensitivity.md`.
- **Candidate selection:** E1 validation Top-1 is 43.02%, while at least one legal candidate succeeds in 75.09%. The 32.08-point gap is a GT-based offline upper bound; 170 prompts have a successful legal candidate but wrong Top-1. E0/E2 show similar gaps. Ten ranking-error figures and full candidate CSVs are listed in `query_diagnosis.md`.
- **Florence/Query geometry:** E1 validation Florence boxes hit at least one current-prompt GT center in 77.0%; final query center is within 20 canvas pixels of a GT center in 80.0%; only 1.27% of post-clamp sample coordinates lie on the boundary. No gross coordinate/offset failure was found. See `roi_coverage.md`.
- **Depth path:** E2's depth-only gradient reaches the shared adapter, but on five training batches its weighted norm averages 0.27% of the grasp-gradient norm. The teacher and depth head are absent at inference. See `depth_diagnosis.md`.

## 3. Minimal changes attempted

1. **Retained:** Correct O0 rotated-rectangle legal check from `sin2θ/cos2θ` to `sinθ/cosθ`. This changes the same new-test result from historical 53.83% / 28.36% paired to 53.91% / 28.80% paired without touching model weights. Four targeted tests pass.
2. **Not retained:** O0 dense-map score as a soft E1 candidate-reranking term. Validation main success falls from 43.0% to 41.5% already at weight 0.25; higher weights worsen it. No test evaluation was performed for this variant.
3. **Not retained:** A train-only six-feature linear E1 candidate calibrator. Validation main success is 42.83% versus 43.02% baseline; pair success improves from 9.95% to 19.39% but remains below O0's 22.45%. The main metric and O0 reference both favor retaining O0. No test evaluation was performed for this variant.

## 4. Confirmed facts versus open causes

Confirmed: the old validity check was wrong; candidate ranking loses many potentially successful E1 grasps; Florence boxes and initial anchors miss some valid centers; O0 Dense prompt fusion separates the strict validation pairs more often than E1. The selected O0 model uses **mask loss weight zero and no Prompt-Swap loss**, so its advantage must not be attributed to either training mechanism.

Not established: that Hungarian matching alone causes the ranking gap; that depth supervision itself is harmful across seeds; that E3 local refinement would improve O0; or that dense calibration would work after broader tuning. The small number of independent validation pair scenes and one training seed limit causal conclusions. Exact candidates, losses, and paired figures are available for follow-up.

## 5. Decision

Use `reports/backups/o0_best_original.pt` (SHA-256 in `checkpoint_manifest.json`) with the corrected `pag_grasp.model.decode_top1` as the current final model. The checkpoint bytes match the original at `runs/baseline_1000_nomask/best.pt`. E3 is **not started**: O0's forced-GT-center geometry was already adequate for both prompts in 90.3% of strict pairs, while the strongest v4 signal is candidate ranking and prompt selection. Adding a local pose refiner before resolving those issues would spend training budget on the less supported bottleneck. If E3 is studied later, first prove zero-residual bypass equality with O0 and select entirely on validation; because this test set has now been used descriptively, a further untouched test split is needed for a new final claim.

### Key implementation

The corrected Dense legality test computes rectangle extents from the decoded **single** angle (actual code in `pag_grasp/model.py`):

```python
theta_map = .5 * torch.atan2(pred['sin2'], pred['cos2'])
ss, cc = theta_map.sin().abs(), theta_map.cos().abs()
extent_x = (ww * cc + hh * ss) / 2
extent_y = (ww * ss + hh * cc) / 2
```

The diagnostic oracle uses the unchanged final Query outputs and the same legality mask as Top-1; GT appears only in the offline success check (full code in `reports/query_diagnose.py`):

```python
candidates, conf, valid, allowed, selected = candidate_data(final, transform)
success = [evaluate_grasp(c.tolist(), current_prompt_gt)[1] for c in candidates]
top1 = success[selected]
oracle_legal = any(ok and legal for ok, legal in zip(success, allowed))
```

The unified recomputation validates exact sample/prompt identity and reads each model's source-coordinate prediction against the same valid GT set (full code in `reports/recompute_metrics.py`). The optional calibrator scores only predicted candidate properties and Florence boxes at inference; it never receives GT outside training/diagnosis. Its failure to improve the main validation metric is why it was not connected to the production predictor.

## 6. Reproduction

Run from the repository root with `/home/fyh/miniconda3/envs/soct/bin/python` on the RTX 3090:

```bash
PY=/home/fyh/miniconda3/envs/soct/bin/python
$PY -m pag_grasp.evaluate --manifest runs/dpag_final_manifest.jsonl --features runs/dpag_final_features --checkpoint reports/backups/o0_best_original.pt --split test --valid-rectangles --output reports/o0_final_corrected.jsonl --device cuda
$PY -m reports.recompute_metrics --manifest runs/dpag_final_manifest.jsonl --split test --prediction O0 reports/o0_final_corrected.jsonl --prediction E0 runs/dpag_e0/final.jsonl --prediction E1 runs/dpag_e1/final.jsonl --prediction E2 runs/dpag_e2/final.jsonl --output reports/metrics_recomputed.csv
$PY -m reports.query_diagnose --name E1 --checkpoint runs/dpag_e1/best.pt --output reports/query_e1_val.csv
$PY -m pag_grasp.diagnose_pairs --manifest runs/manifest_1000.jsonl --features runs/features_1000 --pairs runs/pairs_val_strict_1000.jsonl --predictions reports/o0_val_corrected.jsonl --checkpoint reports/backups/o0_best_original.pt --output reports/prompt_pairs_dense.jsonl --device cuda
$PY -m reports.visualize_prompt_pairs
$PY -m reports.depth_gradients
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest -q tests/test_grasp_geometry.py tests/test_query_diagnostics.py
```

The `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` flag avoids an unrelated broken global Dash pytest plugin (`importlib_metadata` missing in `soct`). The project tests pass with that flag.
