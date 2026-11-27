# PaG-Grasp

**Language-driven planar grasp detection from an RGB image and a text instruction.**

PaG-Grasp uses frozen Florence-2-large-ft for phrase grounding and a prompt vector, and frozen DINOv2-S/14 for image patches. A learned visual adapter feeds a prompt-conditioned semantic head and a language-independent geometry head. Their score maps select one legal rotated grasp rectangle `(x, y, width, height, angle)` in source-image coordinates. The selected inference model uses no depth image, grasp queries or deformable attention.

**Submission PDF:** [Yaohui_Feng.pdf](Yaohui_Feng.pdf). The LaTeX source is in [paper_dense/](paper_dense/).

![PaG-Grasp architecture](paper_dense/pipeline.png)

## Results

On a **custom, scene-disjoint** Grasp-Anything++ test subset of 500 scenes and 2,754 prompts, the selected original Dense checkpoint obtains:

| Metric | Result |
|---|---:|
| Single-prompt Success@25 | **55.81%** |
| Strict same-image two-prompt Success@25 | **24.41%** on 2,298 overlapping pairs from 218 scenes |

Success@25 requires rotated IoU above 0.25 and angle error below 30° modulo 180° against any valid current-prompt ground-truth grasp. The pair metric requires both prompts to pass. This is a project-specific synthetic subset, **not** the official benchmark or a real-robot success rate. The [two-page paper](paper_dense/main.pdf) reports the protocol, a matched training-only depth ablation, and limitations. Later attempts to improve pair success on a separate development validation split did not pass the prespecified gate; the original checkpoint remains selected ([pair v4](docs/logs/pair_v4/final_decision.md), [pair v5](docs/logs/pair_v5/final_decision.md)).

### Same-split comparisons

The following controls and ablations use the same fixed test prompts, pair file, evaluator and valid-rectangle filtering. The selected checkpoint remains fixed; these test comparisons are descriptive.

| Model | Single Success@25 | Strict pair Success@25 |
|---|---:|---:|
| Selected Dense | **55.81%** | **24.41%** |
| Language-blind Dense | 40.85% | 0.00% |
| Dense + part-mask loss (weight 1) | 55.30% | 24.59% |
| 12-epoch Dense, no depth | 55.48% | 24.54% |
| Dense + depth loss (weight 0.01) | 54.39% | 22.98% |
| Dense + depth loss (weight 4.0) | 56.03% | 24.11% |

![Same-split single-prompt and strict-pair results with scene-clustered intervals](docs/logs/figures/comparison_rates.png)

The blind control shows that the instructions affect the prediction. Differences among the remaining trained variants are small, and scene-clustered 95% intervals for their paired differences from the selected Dense checkpoint all include zero. [Difference plot](docs/logs/figures/comparison_deltas.png), [full quantitative record](docs/logs/figures/results.md), and [four paired qualitative cases](docs/logs/figures/qualitative_pairs.png) provide counts, uncertainty, and failure examples. Published methods are not plotted beside these scores because their test splits and success rules differ.

## Setup

Python 3.10 and a CUDA GPU are recommended. The reported runs used an RTX 3090, PyTorch 2.5.1 and the pinned packages in [requirements.txt](requirements.txt). Install a CUDA-compatible PyTorch build for your system, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

Download **Grasp-Anything** and **Grasp-Anything++** from the [dataset project](https://airvlab.github.io/grasp-anything/docs/download/). Pass their common parent directory as `--root`. The code expects at least:

```text
<data-root>/grasp-anything/image/<scene-id>.jpg
<data-root>/grasp-anything-pp/grasp_instructions/<prompt-key>.pkl
<data-root>/grasp-anything-pp/grasp_label_positive/<prompt-key>.pt
<data-root>/grasp-anything-pp/part_mask.zip
```

Download the pretrained `microsoft/Florence-2-large-ft` and `facebook/dinov2-small` models into the Hugging Face cache before extraction or live inference. The code loads them with `local_files_only=True`; their weights and the dataset are not stored in this repository. The selected trained Dense checkpoint **is** included at [reports/backups/o0_best_original.pt](reports/backups/o0_best_original.pt).

## Inference

```bash
python -m pag_grasp.infer \
  --checkpoint reports/backups/o0_best_original.pt \
  --image /path/to/image.jpg \
  --prompt 'Grasp the blue bottle by its neck.' \
  --device cuda
```

The command prints `(x, y, width, height, theta_radians)`. `DensePredictor.predict(image_rgb, prompt)` provides the same interface from Python. The first Florence phrase box and score-fusion weight `alpha=0.5` are fixed in the selected model.

## Reproduce the evaluation

The [fixed split files](splits/README.md) contain the scene IDs, prompts and strict-pair metadata used in the paper. They do not contain images or cached backbone features. After downloading the datasets and model weights:

```bash
DATA_ROOT=/path/to/data
python -m pag_grasp.features \
  --root "$DATA_ROOT" \
  --manifest splits/dense_depth_final_manifest.jsonl \
  --output runs/dense_depth_final_features --device cuda

python -m pag_grasp.evaluate \
  --root "$DATA_ROOT" \
  --manifest splits/dense_depth_final_manifest.jsonl \
  --features runs/dense_depth_final_features \
  --checkpoint reports/backups/o0_best_original.pt \
  --split test --valid-rectangles \
  --output docs/logs/submission/reproduced_final.jsonl --device cuda

python -m reports.compare_dense \
  --pairs splits/dense_depth_final_pairs.jsonl \
  --prediction O0 docs/logs/submission/reproduced_final.jsonl \
  --output docs/logs/submission/reproduced_comparison.json
```

For training, extract frozen features with `pag_grasp.features` on `splits/manifest_1000.jsonl`, then use `pag_grasp.train` with `--mask-weight 0`. The original selection was based on development-validation loss. [reports/final_summary.md](reports/final_summary.md) documents the full protocol and matched depth experiment; `docs/logs/` contains the later pair diagnostics. The exact paper numbers and split hashes are recorded in [paper_dense/numbers.tex](paper_dense/numbers.tex) and [split_sha256.txt](docs/logs/submission/split_sha256.txt).

## Repository layout

| Path | Contents |
|---|---|
| `pag_grasp/` | Selected Dense model, data loading, cached features, training, inference and evaluation |
| `reports/backups/o0_best_original.pt` | Selected inference checkpoint |
| `splits/` | Fixed custom development, validation and test manifests and strict pairs |
| `paper_dense/` | CVPR-template LaTeX source, architecture figure and two-page PDF |
| `docs/logs/` | Experiment decisions and diagnostic records |
| `tests/` | Geometry, prompt-conditioning, depth and paired-loss tests |
| `d_pag_grasp/` | Historical query-based study, not the selected model |

## Scope and citation

The reported result uses one training seed, synthetic images and 2D rectangle labels. Overlapping pairs share scenes and are not independent observations. Florence-2 and DINOv2 remain frozen; the later depth and paired-training variants did not establish a reliable improvement over the selected model. Cite the [paper](paper_dense/main.pdf) and the original [Grasp-Anything++ work](https://airvlab.github.io/grasp-anything/docs/download/) when using this project.
