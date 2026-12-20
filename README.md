# ABAFormer

Code for the article **"ABAFormer: A Multi-Stream Framework for Behavioral Task Classification in Autism
Spectrum Disorder Therapy"**.

ABAFormer classifies short windows (100 frames, about 4 seconds) of ABA therapy sessions from the DREAM dataset
into the three therapy tasks Imitation (IM), Turn-Taking (TT) and Joint Attention (JA). Eye gaze, head orientation
and skeleton each have their own Transformer encoder, a fourth stream models the coupling between gaze and head,
and the streams exchange information through shared bottleneck tokens before a modality gate weights them.
The repository also contains all baselines, the cross-validation and statistics code, the frozen data splits
and the result tables of the paper.

![ABAFormer architecture](results/figures/architecture.png)

*ABAFormer architecture: per-stream tokenizers and intra-stream Transformers for eye gaze, head pose, skeleton and
gaze-head coupling, bottleneck-token fusion, attention pooling, a modality gate and the MLP classifier
(TT, JA, IM). Regenerate with `python scripts/architecture_diagram.py`.*

This is research code. It recognizes therapy tasks in recorded sessions and is not a diagnostic tool.

## Contents

```
ABAFormer/
├── src/abaformer/        Python package
│   ├── cache.py            DREAM JSON -> memory-mapped frame cache
│   ├── data.py             windowing, normalization, batching
│   ├── splits.py           user-level and session-level splits, 5-fold cross-validation
│   ├── models/             abaformer.py (proposed), v1.py (single-encoder Transformer), baselines.py (LSTM, TCN)
│   ├── classical.py        Random Forest and XGBoost on window statistics
│   ├── train.py            training loop, losses, early stopping
│   ├── metrics.py, stats.py   metrics, cluster bootstrap, corrected t-test, Holm correction
│   └── experiment.py       one run: config -> data -> split -> model -> training -> evaluation
├── configs/
│   ├── paths.yaml          where the data, cache and results are (edit this first)
│   ├── base_revision.yaml  common pipeline for all models in the paper
│   ├── v1_paper.yaml       training setup of the first submission
│   ├── models/*.yaml       one file per model
│   └── queues/*.yaml       groups of runs, one per experiment (see below)
├── scripts/              command-line entry points
├── tests/                smoke test on synthetic data
├── data/README.md        how to obtain the DREAM dataset
└── results/
    ├── splits/             frozen splits used in the paper
    ├── tables/             result tables (CSV and LaTeX) produced by scripts/aggregate.py
    └── figures/            figures; figures/paper holds the figures as printed in the article
```

Model names in the code and in the paper:

| Code name | Name in the paper |
|---|---|
| `abaformer` | ABAFormer (proposed) |
| `v1` | Single-encoder Transformer (model of the first submission) |
| `v1cap` | Single-encoder Transformer, size-matched |
| `lstm3`, `tcn`, `rf`, `xgb`, `majority` | LSTM, TCN, Random Forest, XGBoost, majority classifier |
| `P0-user-v1nb`, `P0-session-v1orig` | fixed user-level and session-level splits |
| `P1`, `P2` | 5-fold cross-validation on unseen children and on unseen sessions |

## Installation

Tested with Python 3.10 on Windows 11 with an NVIDIA RTX 5060 Ti (CUDA 12.8) and on the CPU. The code picks CUDA,
Apple silicon (MPS) or the CPU automatically; the MPS path has not been tested for this release.

```bash
git clone https://github.com/Khubaib-Ahmed7/ABAFORMER.git ABAFormer
cd ABAFormer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# install PyTorch for your hardware first, see https://pytorch.org
pip install -r requirements.txt
```

Or with conda: `conda env create -f environment.yml`.

## Quick test without the real data

```bash
python tests/test_smoke.py        # or: python -m pytest tests
python scripts/run_demo.py        # writes demo_run/
```

The demo creates a small synthetic dataset in the DREAM format, builds the frame cache, trains ABAFormer for two
epochs on the CPU and evaluates it. It takes about one minute. The model has the same 579,147 parameters as in the
paper. The scores are meaningless, because the data are random.

## Running on DREAM

1. Download the dataset as described in [data/README.md](data/README.md) and set `data_root` in
   `configs/paths.yaml`.
2. Build the frame cache once. It converts about 17 GB of JSON into a 3.7 GB memory-mapped file.

   ```bash
   python scripts/build_cache.py --data_root /path/to/DREAMdataset
   ```

3. Train a group of runs. Each run writes `results/runs/<model>__<split>__seed<k>/` with the configuration,
   training log, loss curves, split, metrics and test predictions.

   ```bash
   python scripts/run_queue.py configs/queues/e0_v1orig.yaml
   python scripts/run_queue.py configs/queues/e0_v1orig.yaml --dry    # show what is done and what is left
   ```

   Finished runs are skipped and interrupted runs resume from their last epoch. Several runners can be started
   on the same queue to share one GPU.

4. Collect the results into tables and figures.

   ```bash
   python scripts/aggregate.py            # tables/*.csv, bootstrap intervals
   python scripts/operating_point.py      # accuracy after the validation-based threshold adjustment
   python scripts/auc_significance.py     # Table 5
   python scripts/eval_stream_removal.py  # streams removed at test time (Figure 14)
   python scripts/paper_figures.py        # figures as in the article
   python scripts/architecture_diagram.py # Figure 2
   ```

## Reproducing the paper

| Paper item | Queue or script |
|---|---|
| Tables 1 and 3, Figures 3 to 6 and 11 (fixed user-level and session-level splits) | `e0_v1orig.yaml`, `e0_v1orig_classical.yaml` |
| Table 6, Table 7 (columns of the two fixed splits), Figures 7 to 10 and 13 | `e0_ablation_single.yaml` |
| Table 4, Table 5, Figure 12 (cross-validation) | `e1_main_seed0.yaml`, `e1_seeds12.yaml`, `e1_classical.yaml` |
| Ablation in cross-validation (Section 8.1) | `e2_ablation.yaml` |
| Table 7, last column (modality retraining on unseen children) | `e3_modality_trim.yaml` |
| Figure 14 (all seven modality combinations) | `scripts/eval_stream_removal.py` on the `abaformer` P1 runs |
| Window length (Section 3.2) | `e4_window.yaml` |
| Choice of the class weighting in the loss (Section 5) | `phase1_loss_pilot.yaml`, `e5_imbalance.yaml` |
| Training setup of the first submission (note below Table 3) | `scripts/run_v1paper.py` |

Figure 1 (session lengths) and Table 2 (results reported in the literature) do not depend on this code.

Model selection uses the validation set only. The decision thresholds of the reported accuracies are also chosen on
the validation set (`scripts/operating_point.py`). The test set is never used for any choice.

Compute: on one RTX 5060 Ti shared by about six runs, one ABAFormer training run takes about 3.2 hours
(about 8 minutes per epoch). The complete set of experiments in the paper comprises about 280 runs.
`results/tables/all_runs.csv` lists the metrics of every run we trained.

## Code availability

A code availability statement for the article is given in [CODE_AVAILABILITY.md](CODE_AVAILABILITY.md).
If you use this code, please cite the article.

## License

MIT License, see [LICENSE](LICENSE). The DREAM dataset is not covered by this license and is subject to the terms
of its provider.

## Contact

Khubaib Ahmed and Ayesha Kanwal. Questions and bug reports are welcome through the issue tracker of the repository.
