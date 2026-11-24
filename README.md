# PaG-Grasp

PaG-Grasp is a language-driven 2D rectangular grasp detector on Grasp-Anything++. Frozen Florence-2-large-ft supplies a prompt-conditioned vector and soft box prior; frozen DINOv2-S/14 supplies dense visual patches. A trainable semantic head and language-independent geometry head predict a grasp rectangle. The implementation, development diagnostics, held-out subset evaluation, and a two-page English paper draft are in this repository.

## Environment and data

Use the `soct` conda environment (`requirements-soct.txt`) and the Grasp-Anything / Grasp-Anything++ data under `/home/fyh/data`. All scripts accept `--root`. The dataset masks stay in ZIP files. Image size is normalized to a 448×448 canvas; labels are `[quality,x,y,w,h,theta_degrees]`. The model outputs radians. A CUDA GPU is recommended for Florence feature extraction.

## Reproduce the development run

Run from this directory:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/fyh/miniconda3/envs/soct/bin/python
$PY -m pag_grasp.manifest --scenes 1000 --output runs/manifest_1000.jsonl
$PY -m pag_grasp.inspect --manifest runs/manifest_1000.jsonl --count 30 --output runs/inspect_1000
$PY -m pag_grasp.features --manifest runs/manifest_1000.jsonl --output runs/features_1000 --device cuda
$PY -m pag_grasp.train --manifest runs/manifest_1000.jsonl --features runs/features_1000 --output runs/baseline_1000_nomask --epochs 5 --batch-size 8 --mask-weight 0 --device cuda
$PY -m pag_grasp.evaluate --manifest runs/manifest_1000.jsonl --features runs/features_1000 --checkpoint runs/baseline_1000_nomask/best.pt --split val --valid-rectangles --output runs/baseline_1000_nomask/val.jsonl --device cuda
```

The scene-disjoint manifest is deterministic (`seed=42`). The `--mask-weight 0` setting is deliberate: an audit found that many purported part masks are identical across parts of one object. The legal-rectangle decoder uses validation-selected minimum width/height and requires the rotated rectangle to fit inside the image. The chosen checkpoint is the one with lowest validation loss.

For Stage 2 studies, `pag_grasp.pairs` creates conservative same-scene pairs; `pag_grasp.train_swap` supports `--swap-weight` and `--raw-score-weight`. Pair mining requires different object IDs and text, mask IoU<0.1, minimum center separation 28 pixels, and cross-prompt GT rectangle IoU<0.1. The Stage 2 variants were **not** retained: they did not preserve the main validation metric. `pag_grasp.diagnose_pairs` and `pag_grasp.visualize_pairs` isolate Florence box, raw semantic, fused score, and geometry errors. See [the diagnostic record](docs/experiments/pair_diagnosis_2026-11-24.md).

## New held-out subset

The method was fixed before creating `runs/final_test_manifest.jsonl`: 500 new scenes excluded from the 1,000-scene development manifest, 2,667 prompts. Reproduce it with:

```bash
$PY -m pag_grasp.final_split --development-manifest runs/manifest_1000.jsonl --scenes 500 --output runs/final_test_manifest.jsonl
$PY -m pag_grasp.features --manifest runs/final_test_manifest.jsonl --output runs/final_test_features --device cuda
$PY -m pag_grasp.evaluate --manifest runs/final_test_manifest.jsonl --features runs/final_test_features --checkpoint runs/baseline_1000_nomask/best.pt --split test --valid-rectangles --output runs/final_baseline.jsonl --device cuda
```

The selected model reached 55.8% single-prompt success and 29.6% conservative paired success. Success requires rotated IoU>0.25 and angle error<30° modulo 180°. A language-blind model trained from scratch reached 41.2% and 0.3%. Full ablations, denominators, limitations, and checkpoint paths are in [the final experiment record](docs/experiments/final_sealed_2026-11-24.md). These are results on a custom subset, not an official benchmark or comparison against external methods.

Generated caches, checkpoints, predictions, and qualitative figures are under gitignored `runs/`. The official CVPR 2026 author-kit-based two-page draft is [paper/main.tex](paper/main.tex). Its author name and GitHub URL are placeholders until the author supplies them. Build with `cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex`.
