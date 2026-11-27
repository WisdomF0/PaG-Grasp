# Same-image prompt sensitivity diagnosis

The unchanged strict validation-pair file contains 392 pairs from 41 scenes. Pair screening requires different object IDs and text, mask IoU <0.1, GT-center distance ≥28 source pixels, and cross-prompt GT grasp IoU <0.1. The existing pair definition was reused. `reports/prompt_sensitivity_stats.json` contains the numerical summary; `reports/prompt_pairs_dense.jsonl` has the old Dense map/geometry diagnostics for every pair. The 20 distinct-scene panels in `reports/figures/prompt_pairs/` show both prompts on the same image.

| Measure | Result |
|---|---:|
| Exact duplicate Florence `z_T` among the 392 pairs | 0 |
| `z_T` norm range | 19.82–25.20 |
| Pairwise `z_T` cosine, median (P10–P90) | 0.921 (0.863–0.972) |
| O0 top-1 center separation, median (P10–P90) | 146.6 px (0.0–259.0) |
| E1 top-1 center separation, median (P10–P90) | 65.7 px (3.3–214.0) |
| Spearman correlation, `z_T` L2 vs center separation | O0 0.409; E1 0.328 |
| Both prompts correct | Corrected O0 22.4%; E1 9.9% |

Florence's conditions are prompt-dependent and not accidentally shared between prompts. A short distance between two predicted centers alone is not a language failure: some valid grasp regions overlap or lie near each other. For these strict pairs the cross-prompt GT grasp overlap is below 0.1 by construction, reducing—but not eliminating—this ambiguity.

The old Dense model's **raw** part logits rank both prompts' respective GT centers correctly in 6.1% of pairs, while its fused `A_T×Q_g` scores do so in 62.5%. Florence boxes contain both selected GT centers in 49.2% of pairs. At forced GT centers, the Dense geometry fields reach rotated IoU >0.25 for both prompts in 90.3% of pairs. This supports a localization/ranking bottleneck more than a pervasive local geometry failure. The raw/fused ranking comparison also shows that the Florence box prior is materially involved in old-model prompt discrimination.

Each 2×5 panel includes the source image, available part mask, Florence box, GT rectangles, old-model prediction, `A_T`, `Q_g`, `S_T`, E1 initial/final query centers, selected query sampling points, and E1 prediction. For example, `reports/figures/prompt_pairs/03_29ebd6da3916.png` shows two distinct requested objects and different Dense maps; both models happen to pass that pair. The index lists all 20 scene IDs and paths. Some dataset part masks are known to be object-level or equivalent across within-object prompts, so a scalar “wrong target mask” rate would overstate semantic failures; the panels provide the requested qualitative check instead.

The 20 chosen scenes include 9 where neither model passes both prompts, 5 where only O0 does, 3 where only E1 does, and 3 where both do. This selection is illustrative, not a random sample or prevalence estimate.
