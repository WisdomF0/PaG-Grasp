# Submission audit — 2026-11-27

## Deliverables

- Paper: `Yaohui_Feng.pdf` (also built from `paper_dense/main.tex`), two US-letter pages, CVPR template. It contains Abstract, Introduction, Related Work, Method, Experiments, Conclusion, references, a pipeline figure, a qualitative result figure, two equations and a same-split comparison table. Author: Yaohui Feng. Code URL: `https://github.com/WisdomF0/PaG-Grasp`.
- Public source: Dense model, training and evaluation code, fixed split manifests, selected checkpoint, compact experiment summaries and tests. Raw datasets and frozen backbone weights are downloaded separately. Large intermediate checkpoints and feature caches remain local under `runs/`; the two new control prediction records are included with the result figures for auditability.
- Selected model: `reports/backups/o0_best_original.pt`, SHA-256 `3fc157343bbde3e69afc8faa901ece0a12120466199b6bdce276ac1dfa2437f7`. The later pair v4/v5 experiments did not pass the frozen selection gate.

## Verification

- `pdfinfo Yaohui_Feng.pdf`: two pages; no LaTeX overfull or unresolved-reference warnings in `paper_build_pass3.log`.
- `pytest -q tests` with third-party plugin autoload disabled: **18 passed**.
- `python -m compileall -q pag_grasp d_pag_grasp reports` and `git diff --check`: passed.
- `reports.compare_dense` on the published fixed final-pair file and saved O0 predictions reproduces 2,754 prompts, 500 scenes, 55.8097% single Success@25, 2,298 strict pairs from 218 scenes, and 24.4125% pair success (`recompute_compare.json`).
- Direct RGB+text inference on one final-set example chooses the same top-1 center as cached evaluation; the largest parameter discrepancy is 0.00132 source pixels (`live_inference_check.json`). This tiny numeric difference is consistent with the cached half-precision backbone feature path.
- Published split copies have the SHA-256 values in `split_sha256.txt`; the protected checkpoint hash is unchanged.
- The added comparison uses the same final test manifest and pair file for six fixed rows. `docs/logs/figures/comparison_metrics.json` records all pass counts, scene-bootstrap intervals, split hashes and the 3,000-draw seed. `docs/logs/figures/case_index.json` records exact qualitative sample keys and prompts. No new result was used to replace the selected checkpoint.
- The 2026-11-29 writing revision explains the depth motivation and intended VLM integration while identifying the implemented adapter-only supervision on frozen backbones. The revised PDF and its one-file ZIP passed the two-page and archive-integrity checks; see `depth_motivation_revision.md`.

Only the named paper PDF is intended to be emailed to HR, as the programming-test instructions request. The GitHub repository hosts source and supporting material.

## Publication

The source and named PDF were pushed to the public repository at `https://github.com/WisdomF0/PaG-Grasp` on branch `main`. The main submission implementation is commit `02f603ba55fde7a3b96eabf785986a20c20d5014`; `git ls-remote` matched this commit immediately after the first push, and the repository was accessible without signing in. The final PDF is also available locally at the repository root as `Yaohui_Feng.pdf`.
