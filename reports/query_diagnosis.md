# Query candidate and confidence diagnosis

`reports/query_diagnose.py` evaluates all 16 Query outputs against the current prompt's valid GT rectangles. It uses the same rotated IoU and π-periodic angle test as the formal evaluator, and applies the same legal-rectangle mask as `d_pag_grasp.model.decode_top1`. **Best-of-16 is a GT-based offline upper bound, never an inference result.**

| Model / split | Prompts | Formal Top-1 | Legal best-of-16 oracle | Gap | Mean legal candidates |
|---|---:|---:|---:|---:|---:|
| E0 / validation | 530 | 41.32% | 73.77% | 32.45 pp | 12.85 |
| E1 / validation | 530 | 43.02% | 75.09% | 32.08 pp | 12.62 |
| E2 / validation | 530 | 43.40% | 74.15% | 30.75 pp | 12.71 |
| E1 / new test (descriptive only) | 2,686 | 46.20% | 78.07% | 31.87 pp | 12.50 |

For E1 validation, 170/530 prompts have at least one legal successful candidate but a failed Top-1. Among prompts with a legal successful candidate, the best successful candidate's confidence rank has median 2 and 75th percentile 5. The selected query is one of the 12 ROI queries in 78.5% of prompts. At a validation sample's final layer, Hungarian matching marks a mean 4.99 of 16 queries as positives; the offline GT success proportion among matched queries is 70.7%, versus 16.3% among unmatched queries. The matching label and the IoU/angle success rule are related but not identical.

The 10 scene-distinct high-confidence ranking errors in `reports/figures/query_errors/` show the selected wrong rectangle in red and a lower-confidence legal successful candidate in green. Full per-prompt fields, including selected query, confidence, matched-query success, and legal count, are in `reports/query_e{0,1,2}_val.csv` and `reports/query_e1_test.csv`; aggregate figures are in `reports/query_oracle.csv`.

## Minimal ranking experiment on validation only

`reports/rerank_queries.py` samples the frozen O0 dense score map at each E1 candidate center. A GT-free combined score `log(confidence) + α log(dense_score)` reorders legal candidates; the weights were assessed on **validation only**. This does not update any model weights.

| α | Validation Success@25 | Strict pair success |
|---:|---:|---:|
| 0 (unchanged E1) | **43.0%** | 9.9% |
| 0.25 | 41.5% | **13.5%** |
| 0.5 | 40.2% | 12.0% |
| 1 | 39.2% | 10.5% |
| 2 | 38.7% | 9.7% |
| 4 | 38.5% | 9.7% |

The soft dense score improves the correlated pair statistic at α=0.25 but lowers the primary single-prompt metric. It is **not retained** and was not evaluated on the test set. The large oracle gap establishes a ranking/selection opportunity; it does not prove that changing confidence alone will recover the oracle bound. Candidate geometry and semantic identity remain coupled, and GT labels are unavailable at inference.

A second single-change probe fitted a six-feature linear candidate calibrator on 4,430 **training** prompts (54,986 legal candidates), using only E1 confidence, predicted rectangle size, Florence-box relation, and ROI/global slot type. Candidate success labels were computed from training GT; validation GT was used only for evaluation. Validation Success@25 was 42.83% versus E1's 43.02%, while strict pair success rose to 19.39% from 9.95%. It remains below corrected O0's 46.98% single-prompt and 22.45% pair validation results. The main metric did not improve, so this scorer is also **not retained**; no test score was computed. Parameters and exact feature definition are in `reports/calibration_result.json` and `reports/train_calibrator.py`.
