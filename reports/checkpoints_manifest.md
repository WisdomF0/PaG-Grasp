# Dense checkpoint inventory

All paths are relative to the repository root. The original checkpoint is protected and its SHA-256 matches the training output exactly. The chosen epochs for the 12-epoch runs were fixed from validation before the fresh test was evaluated; see `reports/dense_final_selection_frozen.json`.

| Run | Checkpoint | SHA-256 | Selection |
|---|---|---|---|
| Original Dense O0, final recommendation | `reports/backups/o0_best_original.pt` | `3fc157343bbde3e69afc8faa901ece0a12120466199b6bdce276ac1dfa2437f7` | Original validation-loss best, epoch 2 of 5 scheduled |
| Dense O0, 12 epochs | `runs/dense_long_o0/epoch_06.pt` | `9aca629e03e1e2a2784bab8c1639f08e5d2253bb31530ac41c1d431c392921ea` | Validation Success@25 best |
| Dense + depth, λ=0.01 | `runs/dense_long_o1_depth001/epoch_06.pt` | `4e93d494442e2ecc3510c36d5a2344f745ec4e0faef25f5f03f24c7b09dc617e` | Validation Success@25 best, pair tie-break |
| Dense + depth, λ=4.0 | `runs/dense_long_o1_depth4/epoch_02.pt` | `04c5006c7a9f7dbb13d584ffc8587278e16d56e24be4a638bea8bf09fed0728c` | Validation Success@25 best, pair tie-break |

The auxiliary head is saved separately as `depth_head_train_only.pt` in depth run directories. None of the four inference checkpoints contains the teacher or auxiliary head.
