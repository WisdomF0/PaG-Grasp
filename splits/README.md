# Fixed custom splits

These JSONL files record the exact scene-disjoint subsets used in the project. They contain keys, prompts, split labels and pair metadata; they do not contain images, masks or pretrained features. Obtain the datasets separately from the [Grasp-Anything++ project](https://airvlab.github.io/grasp-anything/docs/download/).

| File | Role |
|---|---|
| `manifest_1000.jsonl` | Original development scenes; the `train`, `val` and `test` fields are scene-level assignments. |
| `pairs_train_strict_1000.jsonl` | Same-image strict pairs mined **only** from the original training split for later training experiments. |
| `dense_depth_final_manifest.jsonl` | Fresh 500-scene custom final test used in the two-page paper. |
| `dense_depth_final_pairs.jsonl` | Fixed strict-pair set for that final test. |
| `pair_v3_validation_manifest.jsonl` | Later 300-scene development validation for follow-up paired-success studies. |
| `pair_v3_validation_pairs.jsonl` | Fixed strict pairs for that later validation set. |

The later v3 validation was used repeatedly for method selection. It should not be described as an independent final test. The original checkpoint and its final-test numbers were fixed before the later studies. The SHA-256 values of these files are in `docs/logs/submission/split_sha256.txt`.
