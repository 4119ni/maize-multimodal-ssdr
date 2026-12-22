# Tesla T4 Prototype Notes (Notebook 03)

Run date: 2026-12-21
Hardware: NVIDIA Tesla T4 (14.56 GB VRAM), PyTorch `2.14.1+cu130`, AMP `bfloat16`, `batch_size=16`, 6 epochs, 3 seeds (`42, 101, 202`).
Outputs: `Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb`, `Overleaf/figures/t4_ssdr_prototype_summary.png`.

## Scope

Early GPU smoke test confirming AMP `float32` safety, frozen BatchNorm behavior, and PHO identifiability on a synthetic Track 1 dataset (`n=160`, 5 ordinal grades). Superseded for real-data evaluation by `Code/scripts/run_real_cds_1077_nested.py` and Notebook 05.

## Components Checked

- Structured branch: z-scored weather inputs + linear-orthogonalized cubic B-spline (`n_basis=8, degree=3`), DRO penalty tuned to `df=3.5`. Fit on train split only.
- Vision branch: `resnet18` inside `_FrozenBackbone` (keeps BN/Dropout in eval mode on small batches).
- Orthogonalization: `PostHocOrthogonalizer` over unshuffled training pass after training.
- Head & ensemble: `CumulativeLinkHead` (5 grades), 3-seed mixture decomposing aleatoric vs. epistemic variance.

## Metrics

| Metric | Value |
| --- | --- |
| `pytest` (at run time) | 12 / 12 passed (2.95 s; now 15/15) |
| Peak GPU VRAM | 340.77 MB |
| Max PHO residual | `5.68e-06` |
| Batch invariance (`b=1` vs. `b=16`) | `3.73e-08` |
| Val NLL / RPS / Brier | 1.2866 / 0.3846 / 0.6405 |
| Val QWK / ECE | 0.7228 / 0.2964 |
| Aleatoric / Epistemic var. | 1.8570 / 0.0471 |
| Entropy / Epistemic MI | 1.3678 / 0.0140 |

## Follow-Up (Completed Later)

- Notebook 01 and 03 updated to detect Drive `CD&S/Dataset_Severity/{one..five}` folders.
- Full 1,077-photo archive pulled from OSF `s6ru5` and evaluated in `run_real_cds_1077_nested.py`.
- Real Perambalur APIs pulled in `download_perambalur_data.py`, `download_multimodal_real_apis.py`, and `download_sar_and_india_geo_apis.py`.
