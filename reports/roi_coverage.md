# Florence box, anchor, and sampling coverage

`reports/query_diagnose.py` measured these properties from the unchanged E1 checkpoint. Distances are in the 448×448 model canvas. A Florence box is considered valid if its coordinates are nonnegative and ordered; box hit means it contains **at least one** valid current-prompt GT grasp center. This is a weak indicator of part grounding, not a mask IoU claim.

| E1 split | Prompts | Valid Florence box | Box hits GT center | Initial anchor nearest GT, median / P90 | Final query nearest GT, median / P90 | Initial ≤20 px | Final ≤20 px | Sample points at boundary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 530 | 100% | 77.0% | 13.3 / 63.0 px | 5.8 / 31.9 px | 64.9% | 80.0% | 1.27% |
| New test (descriptive) | 2,686 | 100% | 77.6% | 11.4 / 60.4 px | 5.5 / 34.0 px | 69.2% | 83.0% | 1.18% |

No sample has zero legal final candidates. Boundary rate counts sampling coordinates that equal 0 or 1 **after clamping**; it does not reveal the unclamped overshoot magnitude. `sample_features` maps normalized positions to `[-1,1]` before `grid_sample` and uses `align_corners=False`. Deformable offsets have nonzero gradients in the existing smoke check, and query centers move closer to at least one GT center. These checks do not show a gross coordinate or frozen-offset failure.

The box misses a valid grasp center in roughly 23% of prompts, so it is an imperfect prior. However, E1's legal best-of-16 oracle reaches 75.1% on validation and 78.1% on test, while Top-1 is much lower. The observed bottleneck is therefore not solely lack of spatial coverage. GT boxes were **not** injected at inference; no GT-box oracle score is reported.

Part masks are unreliable for some within-object part prompts in this dataset. The 20 real-pair panels in `reports/figures/prompt_pairs/` include the available mask as a translucent overlay for inspection, but mask overlap is not treated as ground-truth part localization accuracy here. High-confidence wrong Query examples are in `reports/figures/query_errors/`.
