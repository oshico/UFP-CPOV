# Human Action Recognition with VideoMAE — UCF101-10

VCOP 2026/27 (UFP). Effect of unfreezing the last *k* ∈ {0, 1, 2} Transformer blocks of
`MCG-NJU/videomae-base-finetuned-kinetics` on accuracy and compute cost.
**Current state: Milestone 2** (k = 0, 1, 2 trained and compared on validation; the test split is
still untouched — it is only used for the final evaluation).

```
pyproject.toml         dependencies (uv.lock pins exact versions); mise.toml: Python, uv, tasks
configs/base.yaml      all experiment settings (fixed by the assignment + group decisions)
splits/                train.csv, validation.csv, test.csv provided by the teacher
vcop/data.py           split loading, leakage check, decoding, temporal sampling, preprocessing
vcop/model.py          VideoMAE + Linear(768, 10), k-block unfreezing, optimiser groups
vcop/utils.py          config overrides, seeding, environment info
train.py               train on train, model selection on validation (test is never read)
infer.py               top-3 predictions on sample videos (Kinetics head or trained head)
benchmark.py           GPU cost of one training step per k on synthetic batches (no dataset)
report.py              runs/ -> results/: comparison table, confusion matrices, curves
scripts/get_ucf101.sh  download UCF101 and extract the 10 classes
scripts/run_all.sh     train k=0,1,2 with the same config + benchmark + report
notebooks/             colab_milestone2.ipynb: the whole Milestone 2 pipeline on Colab
results/               tables, figures and raw metrics of the runs (committed)
```

## Setup

**Local (mise + uv).** `mise.toml` pins Python 3.12 (same as Colab) and uv; `uv.lock` pins every
dependency.
```bash
mise trust && mise install   # Python + uv; .venv is created and auto-activated in the repo
mise run setup               # uv sync --locked
mise run data                # download UCF101, extract the 10 classes into data/
```
On Linux, PyPI's torch wheels include CUDA. On a machine without an NVIDIA GPU the code runs on
CPU, which is fine for the sanity check and smoke tests but not for the real runs.

**Colab (GPU runtime).** Use the preinstalled torch/transformers instead of syncing a second
copy (~3 GB); the versions actually used are logged in every `metrics.json`.
```bash
!git clone https://github.com/<group>/<repo>.git && cd <repo>
!pip install -q av
!bash scripts/get_ucf101.sh data
```
Keep the videos on the local Colab disk (`/content`), not read directly from Drive, which is
much slower. To skip re-downloading, archive `data/UCF-101` to Drive once and copy it back.

## Run

```bash
python infer.py --split validation --n 8              # 1. sanity check   (mise run sanity)
python train.py --set k=0 debug_per_class=4 epochs=2  # 2. smoke test     (mise run train k=0 debug_per_class=4 epochs=2)
python train.py --set k=0                             # 3. strategy A     (mise run train k=0)
python infer.py --split validation --n 8 --weights runs/k0/best.pt
bash scripts/run_all.sh                               # Milestone 2: k=0,1,2 + benchmark + report
```
Any config key can be overridden with `--set key=value`. Each run writes to `runs/k<k>/`:
`best.pt` (only the trained weights: head + unfrozen blocks, a few KB for k=0) and
`metrics.json` (config, library versions, GPU, total/trainable parameters, epochs run, best
epoch, training time and time per epoch, time spent waiting for data, peak GPU memory,
per-epoch history, validation per-class report and confusion matrix), plus
`val_predictions.csv` (true class, prediction and confidence of every validation video, for
the error analysis).

**Milestone 2 in one command** (same overrides apply to all three strategies, so `k` stays the
only variable; run all three on the same GPU type):
```bash
bash scripts/run_all.sh                     # real runs -> runs/ and results/
bash scripts/run_all.sh epochs=10           # shorter, if the session time is limited
RUNS=runs_smoke OUT=results_smoke bash scripts/run_all.sh debug_per_class=4 epochs=2   # smoke test
```
It runs `train.py` for k=0,1,2, then `benchmark.py` (GPU cost per training step on random
tensors of the real input shape, with no video decoding) and `report.py`, which writes
`results/comparison.md`, `per_class.md`, `top_confusions.md`, `confusion_k*.png`, `curves.png`
and copies the raw `metrics.json`. The Colab version is `notebooks/colab_milestone2.ipynb`.
`report.py` needs matplotlib for the figures (preinstalled on Colab; locally `uv add matplotlib`).

Step 1 checks the preprocessing before any training: with the original Kinetics-400 head,
classes that also exist in Kinetics (playing guitar, playing violin, brushing teeth, push up,
typing) should be predicted correctly. If they are not, the pipeline is wrong.

## Experimental protocol (preliminary)

| | Choice | Reason |
|---|---|---|
| Strategies | k=0: head only; k=1/2: head + last k blocks | Everything else frozen, including the pretrained pooling LayerNorm (`fc_norm`), so runs differ only by the k blocks |
| Temporal sampling | `dense`: 16 frames, stride 4, random start (train) / centre clip (eval) | Same temporal scale as Kinetics training of the checkpoint (tubelets pair consecutive sampled frames); `uniform` (whole video) is the alternative to compare on validation |
| Preprocessing | Eval: resize short side 224, centre crop 224, checkpoint mean/std | Identical to the checkpoint's `VideoMAEImageProcessor`, whose stats are read from the Hub |
| Augmentation | RandomResizedCrop (scale 0.7–1), horizontal flip, same on all frames | Mild crops because Lipstick/EyeMakeup/BrushingTeeth differ by small face regions; no class depends on left/right |
| Optimiser | AdamW, lr 1e-3 (head) / 5e-5 (blocks), wd 0.05 (not on bias/LayerNorm) | One configuration for all k, so k remains the only variable |
| Schedule | 1 epoch linear warm-up + cosine, max 20 epochs, grad clip 1.0 | |
| Batch | 8, no accumulation | Fits a T4 in fp16 for k ≤ 2; Colab's 2 CPUs (video decoding) are the bottleneck |
| Selection | Best val accuracy (ties: val loss), early stopping patience 5 | Accuracy is the main metric |
| Precision | fp16 + GradScaler on T4, bf16 on Ampere+ | Recommended mixed precision |
| Seed | 42 | GPU kernels are not fully deterministic |

These values are a starting point and may only be changed based on **validation** results.

## Methodological safeguards

- `test.csv` is only read for its file names, to assert that no UCF101 group (same actor and
  scene) appears in more than one split. Its videos are not loaded until the final evaluation.
- Class labels come from the UCF101 file names and the fixed class order in the config, so
  label ids are identical in every split and run.
- `blocks[len(blocks) - k:]` is used instead of `blocks[-k:]`, which would unfreeze the whole
  backbone when k=0.
- Frozen layers before the first trainable one build no autograd graph, so k=0 stores no
  backbone activations. Training cost therefore grows with k, as intended for the comparison.

## Milestone 2 — preliminary results (validation only)

The numbers are generated, not typed: after the runs, `results/comparison.md` holds the
comparison table (trainable parameters, accuracy, macro-F1, training time, time per epoch,
peak GPU memory, epochs run, GPU), `results/per_class.md` the per-class precision/recall/F1,
`results/top_confusions.md` the most frequent class confusions, and `results/confusion_k*.png`
and `results/curves.png` the confusion matrices and learning curves.

First full run (seed 42, Colab T4, `bash scripts/run_all.sh`, config in `configs/base.yaml`):

| Metric | k=0 | k=1 | k=2 |
|---|---|---|---|
| Trainable parameters | 7,690 | 7,094,794 | 14,181,898 |
| Trainable (% of 86,234,890) | 0.01 | 8.23 | 16.45 |
| **Validation accuracy** | **1.0000** | **1.0000** | **1.0000** |
| Validation macro-F1 | 1.0000 | 1.0000 | 1.0000 |
| Validation loss | 0.0619 | 0.0033 | 0.0014 |
| Best epoch / epochs run | 2 / 7 | 8 / 13 | 12 / 17 |
| Training time (min) | 5.4 | 10.5 | 13.7 |
| Training time per epoch (s) | 46.0 | 48.4 | 48.5 |
| Time waiting for data (% of epoch) | 59 % | 47 % | 44 % |
| Synthetic step time (ms, no data loading) | 229.4 | 281.6 | 340.0 |
| Peak GPU memory (GB) | 0.76 | 0.99 | 1.41 |

What this run does and does not show:

- **Validation accuracy is saturated.** All strategies reach 100 % (at most one error in some
  epochs), already after the first epoch. Accuracy and macro-F1 therefore cannot rank k=0, 1, 2
  on this validation set, and the validation confusion matrices are diagonal. Only the
  validation loss still separates them (lower for larger k), which says the larger-k models are
  more confident, not that they classify more videos correctly. Whether k matters for accuracy
  can only be seen on the test split, which is reserved for the final evaluation.
- **Cost grows with k.** The synthetic GPU step costs +23 % (k=1) and +48 % (k=2) relative to
  k=0, and peak memory grows from 0.76 to 1.41 GB.
- **The total training time differences are mostly an artefact.** The best epoch is picked by
  accuracy, tied at 1.0 from the first epochs, and ties are broken by validation loss, which
  keeps decreasing by tiny amounts. This delays early stopping more for larger k (7, 13 and 17
  epochs), so 5.4 / 10.5 / 13.7 min mostly reflect the stopping rule. The fair comparison is the
  time per epoch (almost equal, because 44-59 % of each epoch is spent waiting for video
  decoding) and the synthetic step time (which does grow with k).

All values come from **validation**; nothing here was computed on the test split.

## Known problems and limitations (Milestone 2)

- **Small, saturated validation set.** 199 videos from 4 groups per class: one video is 0.5 pp
  of accuracy, and all strategies already score 100 %, so validation cannot tell them apart
  (see the results above). Only seed 42 is used; any difference found later on the test split
  should be checked with other seeds before claiming that one k is better.
- **Stopping rule on a saturated metric.** Selecting by accuracy with a validation-loss
  tie-break makes the best epoch (and so the epochs run and the total training time) depend on
  tiny loss differences. A fixed number of epochs, or selecting by validation loss, would make
  total time comparable; changing it must be justified with validation results and applied to
  every k.
- **Training time is not comparable by itself.** Early stopping makes the strategies run a
  different number of epochs, so compare *time per epoch* (and the synthetic benchmark), not the
  total.
- **Data loading hides the compute cost.** Colab has 2 CPUs and every epoch decodes the videos
  again, so the GPU can sit idle waiting for data. `metrics.json` records the time spent waiting
  (`data_wait_s`) and `benchmark.py` measures the GPU step without data loading; both are needed
  to read the cost of k correctly.
- **Peak memory** in `metrics.json` also includes the validation passes; the synthetic benchmark
  isolates the training step.
- **Hardware.** fp16 (T4) and bf16 (L4/A100) are not comparable; all three strategies must run in
  the same GPU type. GPU kernels are not fully deterministic, so repeated runs differ slightly.
- **One configuration for every k** (learning rates were not tuned per strategy), as the
  assignment asks; the blocks' learning rate (5e-5) may favour or hurt k=1,2 and is a candidate
  for a documented follow-up experiment, separate from the main one.
- **Frozen `fc_norm`.** The pretrained pooling LayerNorm stays frozen for all k (documented
  above), so "trainable" means head + the last k blocks only.
- **Temporal sampling** (`dense` vs `uniform`) was set from the checkpoint's training recipe and
  not yet compared on validation; this is the first complementary experiment to run.
