# Final-test result figures — 2026-11-27

All rows use the same custom Grasp-Anything++ test split: 500 scenes, 2,754 prompts, and 2,298 strict pairs from 218 scenes. Success@25 requires a valid rotated grasp for the current instruction; pair success requires both instructions in a pair to pass. This is not the official benchmark or a robot trial. The original Dense checkpoint remains selected by development validation. The two added controls were also fixed using development data before these descriptive test comparisons; the test did not select a new model. See [figure_protocol.md](figure_protocol.md) for the frozen protocol.

| Method | Single pass / 2,754 | Single (%) | Pair pass / 2,298 | Pair (%) |
|---|---:|---:|---:|---:|
| Selected Dense | 1,537 | 55.81 | 561 | 24.41 |
| Language-blind Dense | 1,125 | 40.85 | 0 | 0.00 |
| Dense + mask loss (weight 1) | 1,523 | 55.30 | 565 | 24.59 |
| 12-epoch Dense, no depth | 1,528 | 55.48 | 564 | 24.54 |
| Dense + depth (weight 0.01) | 1,498 | 54.39 | 528 | 22.98 |
| Dense + depth (weight 4.0) | 1,543 | 56.03 | 554 | 24.11 |

![Absolute rates with scene-clustered 95% intervals](comparison_rates.png)

![Paired differences from the selected Dense checkpoint](comparison_deltas.png)

The blind model loses 14.96 percentage points on single prompts, with a paired scene-bootstrap 95% interval of [−18.29, −11.58] points. Removing both text and box prior yields the same prediction for both prompts; it passes none of these strict pairs. The mask-loss, longer-training, and depth variants differ from the selected checkpoint by at most 1.44 points on either metric, and their paired intervals all include zero. These comparisons do not establish a gain over the protected checkpoint. Resampling used 3,000 whole-scene draws with seed 42, preserving the dependence among prompts and overlapping pairs. Exact counts and intervals are in [comparison_metrics.json](comparison_metrics.json).

## Qualitative cases

![Four same-image pairs with RGB, GT, prediction, Florence box and fused score](qualitative_pairs.png)

The gallery includes one both-pass pair, one partial-pass pair, one both-fail pair with a Florence box miss, and one both-fail pair whose first Florence boxes include both labeled targets. Green outlines mark valid GT grasps, red marks the selected grasp, cyan marks the first Florence box, and the companion heatmap shows the fused target score. The examples are illustrative rather than prevalence estimates. Full prompts, sample keys, outcomes, mask overlap and first-box target hits are recorded in [case_index.json](case_index.json). The paper uses a compact subset of two pairs in [qualitative_pairs.pdf](../../../paper_dense/qualitative_pairs.pdf).

Published methods use different splits, labels, and success protocols, so no external paper scores are plotted on these axes. All six rows here were evaluated through the same local evaluator with valid-rectangle filtering.

Recreate the figures after the dataset and frozen feature cache are available:

```bash
python -m reports.plot_final_results --root /path/to/data --features runs/dense_depth_final_features
python -m paper_dense.draw_qualitative --root /path/to/data --features runs/dense_depth_final_features
```
