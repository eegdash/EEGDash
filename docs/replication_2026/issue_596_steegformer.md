# Issue #596: Within-Subject EEGPT Reproduction of ICLR 2026 ST-EEGFormer Figure G.2a

This document records the EEGDash replication of the within-subject BCI Competition IV-2a (`BCI-IV-2a`) frozen-encoder EEGPT benchmark from **Figure G.2a** of:

> Liuyin Yang, Qiang Sun, Ang Li, and Marc M. Van Hulle (2026).
> *Are EEG Foundation Models Worth It? Comparative Evaluation with Traditional Decoders in Diverse BCI Tasks*.
> International Conference on Learning Representations (ICLR 2026), OpenReview ID [`5Xwm8e6vbh`](https://openreview.net/forum?id=5Xwm8e6vbh).

## Attribution and Upstream Provenance

- **Reference benchmark repository**: [`LiuyinYang1101/STEEGFormer`](https://github.com/LiuyinYang1101/STEEGFormer) at commit `542ee17918c3c2c36ba1d4ea02bedff5eb149370` (MIT License).
  - Preprocessing config: `data_preprocessing/yamls/bci_iv2a.yaml` (lines 8–26)
  - Dataset onboarding tutorial & training recipe: `easy_start/bci_iv2a_dataset_tutorial.ipynb`
  - EEGPT linear-probe wrapper: `benchmark/neural_networks/models/EEGPT.py` (lines 953–974, `LitEEGPTModel`)
  - Optimizer & linear-probing freeze specification: `benchmark/neural_networks/util/utils.py` (`optimizer_spec="linear_prob"`)
  - Dataset specs & unit divisor: `benchmark/neural_networks/util/dataset_specs.yaml` (`bci_iv2a.eegpt_divisor: 1000`)
- **EEGPT foundation model**: Wang et al. (2024), *EEGPT: Pretrained Transformer for Universal and Reliable Representation of EEG Signals* (NeurIPS 2024).
- **Pretrained weights**:
  - HuggingFace repository: `eeg-telecom-paris/eegpt-large-official`
  - Revision: `11e0075c388e282a2762496f7f3775652c9e3db9`
  - File: `weights.safetensors`
  - Direct URL: `https://huggingface.co/eeg-telecom-paris/eegpt-large-official/resolve/11e0075c388e282a2762496f7f3775652c9e3db9/weights.safetensors`
  - Verified SHA-256: `c45c31cb42f68f8b9c630a7739a8084ae5dd6a6608a0d732a5165f180c755a96`
  - Loaded keys: all 102 `target_encoder.*` tensors loaded with `strict=True`.

All credit for the benchmark design, preprocessing protocol, and `LitEEGPTModel` probing architecture belongs to the ST-EEGFormer and EEGPT authors.

---

## Exact Preprocessing & Event-Timing Audit

Both input routes — upstream MOABB `BNCI2014_001` and EEGDash BIDS `nm000139` — run through the identical preprocessing pipeline in [`scripts/replication_2026/repro_iclr_596_steegformer.py`](../../scripts/replication_2026/repro_iclr_596_steegformer.py):

| Setting | Value | Source |
| :--- | :--- | :--- |
| Subjects | 9 (`sub-1` .. `sub-9`) | BCI Competition IV-2a |
| Sessions | T (`0train`) train, E (`1test`) test | 6 runs x 48 trials = 288 train + 288 test / subject (5,184 total) |
| Classes (4) | `left_hand=0`, `right_hand=1`, `feet=2`, `tongue=3` | `downstream_task_specs.yaml` |
| EEG channels (22) | `Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz` | `bci_iv2a.yaml` (3 EOG channels excluded) |
| Notch filter | `[50, 100]` Hz at native 250 Hz (`notch_widths = freqs / 200`) | `bci_iv2a.yaml` |
| Bandpass filter | `0.1–75.0` Hz zero-phase FIR (`fir_design="firwin"`) | `bci_iv2a.yaml` |
| Resampling | `250 Hz -> 256 Hz` (`raw.resample(256, npad="auto")`) | `bci_iv2a.yaml` |
| Imagery window | `[2.0, 6.0)` s relative to trial start -> `1,024` samples at 256 Hz | `bci_iv2a.yaml` |
| Unit scaling | Volts x `1e3` -> millivolts (`uV / 1000`, `eegpt_divisor: 1000`) | `dataset_specs.yaml` + `EEGPTDataTransformerWithChannelSelection` |

### BIDS Cue / Trial-Start Reconciliation (`nm000139`)

Inspection of raw BNCI `.mat` (`A01T.mat`), MOABB `BNCI2014_001`, and EEGDash BIDS `nm000139` confirms:

1. In `nm000139`, every BIDS `events.tsv` / MNE annotation onset records the **0-based trial-start timestamp** ($t = 0\text{ s}$, fixation cross), matching MOABB's `BNCI2014_001` stimulus channel with **0-sample offset** across all 5,184 trials (`sub-1` run-0 first five onsets: samples `[250, 2253, 4171, 6123, 8131]` at 250 Hz on both routes), even though the BIDS `duration` column lists `4.0` s (the duration of motor imagery).
2. Slicing `[trial_start + 2.0 s, trial_start + 6.0 s)` after rescaling trial-start indices (`round(sample_250 * 256 / 250)`) yields exact `(288, 22, 1024)` tensors aligned with the 4-second cue-locked motor-imagery window on both routes.
3. Note on 1-based MATLAB indexing: `easy_start/bci_iv2a_dataset_tutorial.ipynb` reads raw MATLAB 1-based `sd['trial']` indices (`[251, 2254, ...]`) directly without subtracting 1 (a 1-sample / 4 ms offset relative to 0-based Python indexing), whereas both MOABB `BNCI2014_001` and EEGDash `nm000139` use 0-based sample indices (`[250, 2253, ...]`).

### MNE 1.14-dev Montage Compatibility Shim

MNE `1.14.0.dev300` renamed the `"standard_1005"` montage to `"fsaverage_1005"`, while MOABB `1.7.2` (`moabb.datasets.bnci.base._convert_run`) still calls `make_standard_montage("standard_1005")`. The script isolates this workaround in `MoabbStandard1005MontageShim`, a context manager that patches both `mne.channels.make_standard_montage` and `moabb.datasets.bnci.base.make_standard_montage` strictly during MOABB data loading and always restores the original callables on exit.

---

## Architecture & Training Recipe

`STEEGFormerEEGPT` preserves `LitEEGPTModel` (`EEGPT.py#L953-L974`) while reusing Braindecode's `braindecode.models.EEGPT` encoder and `_LinearConstraintProbe` head:

- **Bit-exact encoder verification**: `braindecode.models.EEGPT(..., chan_proj_type="none", patch_size=64, patch_stride=64, embed_num=4, embed_dim=512, depth=8, num_heads=8, mlp_ratio=4.0, qkv_bias=True, layer_norm_eps=1e-6)` matches ST-EEGFormer's `EEGTransformer` (`CHANNEL_DICT` indices identical, `max_abs_diff = 0.0` on identical inputs and weights).
- **22-channel projection workaround**: Braindecode's built-in `chan_proj_type="conv1d_constraint"` enforces `n_chans_target=19` (`EEGPT_19_CHANNELS`). To preserve ST-EEGFormer's exact `22 -> 22` learned spatial projection over all 22 BCI-IV-2a channels, `STEEGFormerEEGPT` instantiates `EEGPT(..., chan_proj_type="none")` preceded by `Conv1dWithConstraint(22, 22, kernel_size=1, max_norm=1.0)`.
- **Parameter-freezing invariants (`linear_prob`)**:
  - Frozen `target_encoder`: `25,287,168` parameters (`requires_grad=False`, permanently in `eval()` mode)
  - Trainable `chan_conv`: `506` parameters (`requires_grad=True`)
  - Trainable probe head (`Dropout(0.5) -> LinearWithConstraint(2048, 16, max_norm=1.0) -> Flatten -> LinearWithConstraint(256, 4, max_norm=0.25)`): `33,812` parameters (`requires_grad=True`)
  - Total: `25,321,486` parameters (`34,318` trainable, `0.136%`)
- **Optimization**: AdamW (`lr=1e-3`, `min_lr=1e-6`, `weight_decay=0.05`), 100 epochs, 10-epoch linear warmup + per-iteration half-cycle cosine decay, batch size `16`, batch Mixup (`alpha=0.2`, `prob=0.9`) + label smoothing (`0.1`) with soft-target cross-entropy, CUDA AMP (`GradScaler`), deterministic seed `0`.

---

## Subject-1 Input & Tensor Parity

Comparing `sub-1` between MOABB `BNCI2014_001` and EEGDash `nm000139`:

| Stage / Session | Shape / Runs | Trial IDs & Labels | Max Abs Diff | Mean Abs Diff | Pearson `r` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Pre-resample filtered (`0train`, 250 Hz) | 6 runs x 22 ch | Identical | `1.23e-05 uV` | — | `0.999999999999971` |
| Pre-resample filtered (`1test`, 250 Hz) | 6 runs x 22 ch | Identical | `1.20e-05 uV` | — | `0.999999999999973` |
| Post-resample epoched (`0train`, 256 Hz) | `(288, 22, 1024)` | 288/288 identical | `6.73e-03 mV` | `5.05e-04 mV` | `0.997958` |
| Post-resample epoched (`1test`, 256 Hz) | `(288, 22, 1024)` | 288/288 identical | `1.86e-02 mV` | `6.00e-04 mV` | `0.996878` |

**Root cause of the pre- vs. post-resample delta**: Prior to resampling, the two routes match to 24-bit BDF quantization precision (`max_abs_diff = 1.23e-5 uV`, `r = 1.00000000`). However, the BDF container in `nm000139` pads each 250 Hz run to an integer multiple of 1 second (`96,750` samples = `387.000 s`) whereas the raw `.mat` / MOABB run has `96,735` samples (`386.940 s`, a `+15`-sample delta on every `sub-1` run). During whole-run FFT resampling (`raw.resample(256, npad="auto")`), `96,750 * 256 / 250 = 99,072.0` (exact integer, effective rate `256.00000 Hz`) whereas `96,735 * 256 / 250 = 99,056.64 -> 99,057` (effective rate `256.00093 Hz`), introducing up to a `0.36`-sample (`1.4 ms`) phase drift by the end of a 6.5-minute run. Because downstream users of `nm000139` do not have MOABB's original run lengths, we intentionally leave `nm000139` uncropped and measure end-to-end downstream parity directly.

---

## All-9-Subjects Within-Subject Diagonal Results (RTX 4070)

Every subject was trained on T (`0train`, 288 trials) and evaluated on E (`1test`, 288 trials) with identical config, seed `0`, and verified checkpoint digest on both routes:

| Subject | BNCI Bal. Acc | EEGDash Bal. Acc | Delta (EEGDash - BNCI) | BNCI Acc | EEGDash Acc | BNCI Loss | EEGDash Loss | Pred. Agreement | Test Tensor `r` | BNCI Time (s) | EEGDash Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sub-1` | 0.4792 | 0.4688 | -0.0104 | 0.4792 | 0.4688 | 1.2345 | 1.2399 | 275 / 288 (95.49%) | 0.996878 | 50.9 | 50.2 |
| `sub-2` | 0.2812 | 0.2882 | +0.0069 | 0.2812 | 0.2882 | 1.6532 | 1.6584 | 272 / 288 (94.44%) | 0.987107 | 50.2 | 50.4 |
| `sub-3` | 0.4097 | 0.4236 | +0.0139 | 0.4097 | 0.4236 | 1.4490 | 1.4447 | 268 / 288 (93.06%) | 0.993992 | 50.2 | 50.2 |
| `sub-4` | 0.3785 | 0.4028 | +0.0243 | 0.3785 | 0.4028 | 1.4684 | 1.4706 | 271 / 288 (94.10%) | 0.997292 | 50.2 | 50.2 |
| `sub-5` | 0.3333 | 0.3403 | +0.0069 | 0.3333 | 0.3403 | 1.6244 | 1.6205 | 269 / 288 (93.40%) | 0.996413 | 50.2 | 50.2 |
| `sub-6` | 0.3403 | 0.3472 | +0.0069 | 0.3403 | 0.3472 | 1.5295 | 1.5373 | 280 / 288 (97.22%) | 0.998305 | 50.2 | 50.2 |
| `sub-7` | 0.3958 | 0.3889 | -0.0069 | 0.3958 | 0.3889 | 1.4991 | 1.5049 | 275 / 288 (95.49%) | 0.998629 | 50.2 | 50.2 |
| `sub-8` | 0.3715 | 0.3542 | -0.0174 | 0.3715 | 0.3542 | 1.5041 | 1.4980 | 277 / 288 (96.18%) | 0.994385 | 50.2 | 50.2 |
| `sub-9` | 0.4757 | 0.4757 | +0.0000 | 0.4757 | 0.4757 | 1.1717 | 1.1744 | 279 / 288 (96.88%) | 0.998941 | 50.2 | 50.2 |
| **Mean ± Std** | **0.3850 ± 0.0610** | **0.3877 ± 0.0584** | **+0.0027 ± 0.0121** | **0.3850 ± 0.0610** | **0.3877 ± 0.0584** | **1.4593 ± 0.1516** | **1.4610 ± 0.1509** | **2,466 / 2,592 (95.14%)** | — | **452.3 s total** | **451.8 s total** |

*(Balanced accuracy equals accuracy on every subject because BCI-IV-2a E-session test splits are exactly balanced with 72 trials per class. Mean Cohen's kappa: `0.1800 ± 0.0813` on BNCI vs `0.1836 ± 0.0779` on EEGDash.)*

### Relation to Paper Figure G.2a

- **Route parity**: EEGDash `nm000139` reproduces the upstream MOABB `BNCI2014_001` route within `+0.27 pp` mean balanced accuracy (`0.3877` vs `0.3850`), `+0.0017` mean test loss (`1.4610` vs `1.4593`), and **95.14% trial-level prediction agreement** (`2,466 / 2,592` identical predictions) despite the 15-sample BDF container padding during whole-run FFT resampling.
- **Paper comparison note (unverified figure-read caveat)**: The ST-EEGFormer repository does not publish raw per-subject CSV tables for Figure G.2a, and the OpenReview PDF is not programmatically archived here. Accordingly, no exact paper CSV number is claimed; our reproduced range (`38.50%–38.77%` mean balanced accuracy across 9 subjects, `28.1%–47.9%` per subject) is qualitatively consistent with the paper's central finding in Figure G.2a that frozen-encoder EEGPT linear probing performs weakly on within-subject 4-class BCI-IV-2a motor imagery compared to compact decoders such as EEGNet (`~68–72%` on `sub-1` in the authors' notebook) and traditional Riemannian baselines.

---

## Environment & Reproduction Commands

### Verified Software & Hardware Environment

- Python: `3.12.3`
- Hardware: `NVIDIA GeForce RTX 4070` (12 GiB VRAM), CUDA `13.2`
- Packages: `torch==2.16.0+cu132`, `mne==1.14.0.dev300+gb013b6495`, `moabb==1.7.2`, `braindecode==2.1.0`, `eegdash==0.9.1`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `safetensors==0.8.0`

### Reproducing the Full 9-Subject Paired Evaluation

```bash
export EEGDASH_CACHE_DIR=/path/to/eegdash_cache
export MNE_DATA=/path/to/mne_data
export HF_HOME=/path/to/huggingface_cache

PYTHONPATH=. python scripts/replication_2026/repro_iclr_596_steegformer.py \
  --subjects 1 2 3 4 5 6 7 8 9 \
  --epochs 100 \
  --warmup-epochs 10 \
  --batch-size 16 \
  --lr 1e-3 \
  --seed 0 \
  --device cuda \
  --output-json results_issue_596.json
```

Pass `--download` and `--allow-hf-download` on first run if `nm000139` or `eeg-telecom-paris/eegpt-large-official` are not yet cached locally.

### Running the Offline Unit Tests

```bash
PYTHONPATH=. pytest tests/unit_tests/test_replication_596_steegformer.py -vv
```
