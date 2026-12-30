# Issue #598: NeuroAtlas Figure 5b EEGPT Linear Probe Reproduction (BCI IV-2a)

This report documents the end-to-end reproduction of the **NeuroAtlas** Figure 5b
frozen-EEGPT linear probe on **BCI Competition IV-2a** (`BNCI2014_001`), comparing
upstream **MOABB** (`BNCI2014_001`) against **EEGDash** (`nm000139`) across all
9 subjects and all 9 leave-one-subject-out (LOSO) folds.

## 1. Upstream Reference & Verified Protocol

- **Paper**: *NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and
  Brain-Computer Interfaces* (NeurIPS 2026, arXiv:2605.14698v2), Figure 5b and
  Appendix C.4 / D.6.
- **Upstream repository**: `kkontras/NeuroAtlas` at pinned commit
  `0eacf81839e3d9edf9e744a8028f443cbd4f62a9`.
- **Inspected upstream files**:
  - `src/neuroatlas/configs/benchmarks/bci_motor_imagery.yaml` (`token_flattening` variant, Figure 5b)
  - `src/neuroatlas/extensions/datasets/dataio/bci.py` (`loso_split`)
  - `src/neuroatlas/extensions/datasets/dataio/bci_formats.py` (`eegpt -> bendr`, 256 Hz, 50 Hz line notch)
  - `src/neuroatlas/extensions/datasets/dataio/moabb_loader.py` (`load_and_preprocess_moabb`, `resolve_confound_control`)
  - `src/neuroatlas/extensions/models/eegpt.py`, `backbones/eegpt.py`, `backbones/eegpt_encoder.py`, `backbones/_checkpoint_download.py`
  - `src/neuroatlas/benchmarking_helpers/probes/probe.py` (`train_probe`, `C_SELECTION_METRIC = "cohen_kappa"`)
  - `src/neuroatlas/extensions/tasks/linear_probe.py` (`probe_features`)

### Verified Preprocessing & Probe Contract

1. **Channels & units**: 22 monopolar EEG channels in native order (`Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz`), excluding EOG/stim channels; Volts scaled to microvolts (`x * 1e6`).
2. **Filtering & resampling**: 50 Hz and 100 Hz notch filter (`np.arange(50, 250/2, 50)`), 4–40 Hz band-pass filter (confound control), common average reference (CAR), resampled to `256.0` Hz (`bendr` model format for EEGPT).
3. **Confound-controlled trial window**: `[1, 4)` s after the visual cue (`768` samples at 256 Hz = 12 EEGPT patches of 64 samples). Both sessions (`0train` / T and `1test` / E) are included with zero exclusions: `576` trials/subject (`288 + 288`), `5,184` trials total across 9 subjects (`feet=0, left_hand=1, right_hand=2, tongue=3`).
4. **Frozen EEGPT encoder (`token_flattening`)**:
   - Official target encoder (`eegpt_mcae_58chs_4s_large4E.ckpt`, 102 `target_encoder.*` tensors) fetched from the ungated bit-identical Hugging Face mirror `eeg-telecom-paris/eegpt-large-official` (`weights.safetensors`).
   - Verified SHA-256 digest: `c45c31cb42f68f8b9c630a7739a8084ae5dd6a6608a0d732a5165f180c755a96` (matches NeuroAtlas `_checkpoint_download.py`).
   - BCI input scaling `uV -> mV` (`* 1e-3`), no second CAR inside the backbone.
   - Output per trial: `(12, 4, 512)` flattened in patch order to `24,576` float32 features.
   - Encoder numerical parity against upstream NeuroAtlas `EEGTransformer`: `max_abs_diff = 0.000e+00` on `(8, 22, 768)` float32 inputs.
5. **9-fold LOSO linear probe**:
   - `StandardScaler` + unweighted L2 `LogisticRegression(solver="lbfgs", max_iter=1000, random_state=0)`.
   - Tuned `C` grid: `{0.001, 0.01, 0.1, 1.0, 10.0, 100.0}` selected by strictly maximizing validation Cohen's kappa (`score > best_val_kappa`).
   - Separate fixed `C = 1.0` check on the same 9 folds.
6. **Equation 4 chance-normalized balanced accuracy** (`bci_motor_imagery.yaml`, App. C.4 Eq. 4):

   $$\mathrm{BA}_{\mathrm{Eq.4}} = \frac{\mathrm{BA} - 1/K}{1 - 1/K} \times 0.5 + 0.5$$

   For $K = 4$, raw chance $\mathrm{BA} = 0.25$ maps to `0.50` (`50.0%`) and perfect $\mathrm{BA} = 1.0$ maps to `1.00` (`100.0%`). Across-subject spread is reported as population SD (`ddof=0`), matching `bci_motor_imagery.yaml`.

---

## 2. Environment, Versions & Reproducible Commands

### Software & Hardware Versions

| Component | Version / Hardware |
| --- | --- |
| Python | `3.12.3` |
| OS / Platform | `Linux-7.0.0-44-generic-x86_64-with-glibc2.39` |
| GPU | `NVIDIA GeForce RTX 4070` (12 GiB VRAM) |
| PyTorch | `2.16.0+cu132` (`cuda_available=True`) |
| NumPy / SciPy | `2.5.5` / `1.18.1` |
| scikit-learn | `1.10.0` |
| MNE-Python | `1.14.0.dev300+gb013b6495` |
| MOABB / Braindecode | `1.7.2` / `2.1.0` |
| EEGDash | `0.9.1` |

> **Compatibility note (MNE 1.14 + MOABB 1.7.2):** MNE 1.14 removed the legacy `"standard_1005"` montage alias (in favor of `"fsaverage_1005"`), whereas MOABB 1.7.2 `bnci/base.py` still calls `make_standard_montage("standard_1005")`. `repro_neurips_598_neuroatlas.py` isolates a caller-level context manager (`_LegacyStandardMontageCompat`) around MOABB loading to map `"standard_1005" -> "fsaverage_1005"` without mutating MOABB or MNE globally.

### Exact Reproduction Commands

```bash
export EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash
export MNE_DATA=/home/molin/eegdash_swarm_cache/mne_data
export HF_HOME=/home/molin/eegdash_swarm_cache/huggingface
export PYTHONPATH="$PWD"

# 1. GPU-locked EEGPT embedding extraction (all 9 subjects, MOABB + EEGDash)
flock -w 1800 /tmp/eegdash_gpu.lock \
  /home/molin/.venv-eegdash-swarm/bin/python -u \
  scripts/replication_2026/repro_neurips_598_neuroatlas.py \
    --stage extract \
    --cache-dir "$EEGDASH_CACHE_DIR" \
    --mne-data "$MNE_DATA" \
    --device cuda:0 \
    --batch-size 64 \
    --embeddings-cache /tmp/issue_598_embeddings.npz

# 2. CPU 9-fold LOSO linear probing (tuned C-grid + fixed C=1.0)
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /home/molin/.venv-eegdash-swarm/bin/python -u \
  scripts/replication_2026/repro_neurips_598_neuroatlas.py \
    --stage probe \
    --embeddings-cache /tmp/issue_598_embeddings.npz \
    --output-json /tmp/issue_598_results.json

# 3. Offline unit tests and style checks
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  /home/molin/.venv-eegdash-swarm/bin/pytest \
  tests/unit_tests/test_replication_598_neuroatlas.py -v
```

---

## 3. Exact 9-Fold LOSO Manifest (`seed=42`, `val_ratio=0.1`)

Generated by `build_loso_folds` (exact match to `neuroatlas.extensions.datasets.dataio.bci.loso_split`):

| Fold | Test Subject | Val Subject | Train Subjects (7) | Train / Val / Test Trials |
| ---: | ---: | ---: | --- | --- |
| 0 | 1 | 3 | 7, 2, 9, 4, 6, 5, 8 | 4,032 / 576 / 576 |
| 1 | 2 | 3 | 7, 1, 9, 4, 6, 5, 8 | 4,032 / 576 / 576 |
| 2 | 3 | 2 | 7, 1, 9, 4, 6, 5, 8 | 4,032 / 576 / 576 |
| 3 | 4 | 2 | 7, 1, 9, 3, 6, 5, 8 | 4,032 / 576 / 576 |
| 4 | 5 | 2 | 7, 1, 9, 3, 6, 4, 8 | 4,032 / 576 / 576 |
| 5 | 6 | 2 | 7, 1, 9, 3, 5, 4, 8 | 4,032 / 576 / 576 |
| 6 | 7 | 2 | 6, 1, 9, 3, 5, 4, 8 | 4,032 / 576 / 576 |
| 7 | 8 | 2 | 6, 1, 9, 3, 5, 4, 7 | 4,032 / 576 / 576 |
| 8 | 9 | 2 | 6, 1, 8, 3, 5, 4, 7 | 4,032 / 576 / 576 |

---

## 4. Input Tensor & Embedding Parity (MOABB vs EEGDash `nm000139`)

Two exact data-representation differences were discovered and verified on all 108 recordings (9 subjects x 2 sessions x 6 runs):

1. **BIDS `events.tsv` onset convention (`+2.0` s cue offset)**: `nm000139` BIDS `events.tsv` records the raw trial-start trigger (`t = 0`, matching the BNCI MATLAB stim channel), whereas `braindecode.datasets.moabb.MOABBDataset` shifts annotations by `BNCI2014_001.interval[0] = +2.0` s to visual cue onset. Shifting `nm000139` MI annotations by `+2.0` s aligns all 5,184 trials to the exact `[1, 4)` s post-cue window with **100% exact label match** (`576/576` trials per subject).
2. **BDF 1-second record padding (`BAD_ACQ_SKIP`, 0.06 s = 15 samples at 250 Hz)**: Every MOABB run is `96,735` samples (`386.94` s), whereas BDF pads all 108 `nm000139` runs to integer 1-second records (`96,750` samples = `387.00` s) with a trailing `BAD_ACQ_SKIP` annotation of `0.06` s.
   - **Before resampling** (after pick, V->uV, notch, 4–40 Hz bandpass, CAR), MOABB and EEGDash match to `7.56e-6 uV` (24-bit BDF quantization).
   - **After MNE FFT resampling to 256 Hz** on untrimmed BDFs, `96,735 -> 99,057` (`ratio = 1.02400372`) vs `96,750 -> 99,072` (`ratio = 1.02400000`) induces a progressive sub-sample phase shift up to ~0.36 samples (~1.4 ms) across each 387 s run, yielding `r = 0.998259` on trial waveforms and `r = 0.999485` on frozen EEGPT embeddings.
   - **Cropping the BDF-declared trailing `BAD_ACQ_SKIP`** prior to resampling restores exact sample length (`96,735`) and yields `max_abs_diff = 1.19e-5 uV` (`r = 0.99999999999994`) on trial tensors and `max_abs_diff = 1.43e-5` (`r = 1.00000000`) on 24,576-dim EEGPT embeddings.

| Subject | Trials (MOABB / EEGDash) | Labels Exact | Untrimmed Max Diff (uV) | Untrimmed Pearson r | `BAD_ACQ_SKIP`-Trimmed Max Diff (uV) | `BAD_ACQ_SKIP`-Trimmed Pearson r |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| 1 | 576 / 576 | True | 4.8797 | 0.997897 | 1.097e-05 | 1.000000000000 |
| 2 | 576 / 576 | True | 3.7677 | 0.998024 | 1.001e-05 | 1.000000000000 |
| 3 | 576 / 576 | True | 3.4877 | 0.998300 | 9.537e-06 | 1.000000000000 |
| 4 | 576 / 576 | True | 5.6940 | 0.998061 | 1.144e-05 | 1.000000000000 |
| 5 | 576 / 576 | True | 3.6197 | 0.998055 | 1.049e-05 | 1.000000000000 |
| 6 | 576 / 576 | True | 2.8678 | 0.998674 | 1.144e-05 | 1.000000000000 |
| 7 | 576 / 576 | True | 3.7991 | 0.997958 | 1.168e-05 | 1.000000000000 |
| 8 | 576 / 576 | True | 2.8735 | 0.998550 | 1.049e-05 | 1.000000000000 |
| 9 | 576 / 576 | True | 5.2338 | 0.998815 | 1.192e-05 | 1.000000000000 |
| **Overall** | **5,184 / 5,184** | **True** | **5.6940** | **0.998259 (mean)** | **1.192e-05** | **1.000000000000** |

Frozen EEGPT `token_flattening` embedding parity (`(576, 24576)` per subject):
- **Untrimmed EEGDash vs MOABB**: `overall_max_abs_diff = 0.5299`, `mean_abs_diff = 0.0323`, `mean_subject_pearson_r = 0.999485` (`min = 0.999395`).
- **`BAD_ACQ_SKIP`-trimmed EEGDash vs MOABB**: `overall_max_abs_diff = 1.4305e-05`, `mean_abs_diff = 4.3085e-07`, `mean_subject_pearson_r = 0.99999999999991` (`min = 0.99999999999986`).

---

## 5. Headline Results Summary (9-Fold LOSO, 5,184 Test Trials)

| Pipeline | C Selection | Raw BA (Mean +/- SD) | Eq. 4 Fig. 5b (Mean +/- SD) | Test Kappa (Mean +/- SD) | Macro-F1 (Mean +/- SD) | Agreement vs MOABB |
| --- | --- | --- | --- | --- | --- | --- |
| Upstream MOABB (`BNCI2014_001`) | Val-kappa grid | `0.3611 +/- 0.0976` | `0.5741 +/- 0.0651` | `0.1481 +/- 0.1302` | `0.3420 +/- 0.1109` | Reference |
| EEGDash (`nm000139`, untrimmed BDF) | Val-kappa grid | `0.3625 +/- 0.0958` | `0.5750 +/- 0.0639` | `0.1499 +/- 0.1278` | `0.3442 +/- 0.1089` | `4,938 / 5,184` (`95.25%`) |
| EEGDash (`nm000139`, `BAD_ACQ_SKIP`-trimmed) | Val-kappa grid | `0.3642 +/- 0.0959` | `0.5761 +/- 0.0639` | `0.1523 +/- 0.1278` | `0.3452 +/- 0.1091` | `5,077 / 5,184` (`97.94%`) |
| Upstream MOABB (`BNCI2014_001`) | Fixed `C = 1.0` | `0.3636 +/- 0.1013` | `0.5757 +/- 0.0675` | `0.1515 +/- 0.1350` | `0.3472 +/- 0.1120` | Reference |
| EEGDash (`nm000139`, untrimmed BDF) | Fixed `C = 1.0` | `0.3650 +/- 0.1000` | `0.5766 +/- 0.0667` | `0.1533 +/- 0.1333` | `0.3483 +/- 0.1110` | `4,981 / 5,184` (`96.08%`) |
| EEGDash (`nm000139`, `BAD_ACQ_SKIP`-trimmed) | Fixed `C = 1.0` | `0.3642 +/- 0.1007` | `0.5761 +/- 0.0671` | `0.1523 +/- 0.1342` | `0.3479 +/- 0.1112` | `5,172 / 5,184` (`99.77%`) |

All 9 folds converged within `max_iter=1000` across all 6 rows (`9/9 converged`).

---

## 6. Per-Fold Paired Evaluation Tables

### 6.1 Validation-Kappa Tuned `C` (Upstream MOABB vs EEGDash `nm000139` Untrimmed)

| Fold | Test / Val Subj | C (M / E) | Val Kappa (M / E) | Raw BA (M / E) | Eq. 4 Fig. 5b (M / E) | Test Kappa (M / E) | Agree / 576 (%) | Diff (M-only / E-only ok) | Mean Prob Diff | Probe Time (M / E) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| 0 | 1 / 3 | 10 / 10 | 0.2940 / 0.2847 | 0.4167 / 0.4253 | 0.6111 / 0.6169 | 0.2222 / 0.2338 | 560 (97.22%) | 16 (4 / 9) | 0.0121 | 22.4s / 22.7s |
| 1 | 2 / 3 | 1 / 0.001 | 0.3588 / 0.3542 | 0.2899 / 0.2899 | 0.5266 / 0.5266 | 0.0532 / 0.0532 | 493 (85.59%) | 83 (22 / 22) | 0.1590 | 23.3s / 22.7s |
| 2 | 3 / 2 | 10 / 10 | 0.0694 / 0.0671 | 0.5017 / 0.5052 | 0.6678 / 0.6701 | 0.3356 / 0.3403 | 564 (97.92%) | 12 (3 / 5) | 0.0110 | 23.1s / 23.2s |
| 3 | 4 / 2 | 10 / 10 | 0.0463 / 0.0440 | 0.2969 / 0.2951 | 0.5312 / 0.5301 | 0.0625 / 0.0602 | 556 (96.53%) | 20 (6 / 5) | 0.0159 | 20.7s / 21.5s |
| 4 | 5 / 2 | 0.001 / 0.001 | 0.0324 / 0.0301 | 0.2517 / 0.2535 | 0.5012 / 0.5023 | 0.0023 / 0.0046 | 566 (98.26%) | 10 (1 / 2) | 0.0065 | 20.5s / 21.1s |
| 5 | 6 / 2 | 0.1 / 0.001 | 0.0324 / 0.0347 | 0.2899 / 0.2917 | 0.5266 / 0.5278 | 0.0532 / 0.0556 | 515 (89.41%) | 61 (20 / 21) | 0.0921 | 22.1s / 25.1s |
| 6 | 7 / 2 | 0.001 / 0.001 | 0.0370 / 0.0417 | 0.2552 / 0.2656 | 0.5035 / 0.5104 | 0.0069 / 0.0208 | 562 (97.57%) | 14 (3 / 9) | 0.0087 | 23.0s / 24.2s |
| 7 | 8 / 2 | 100 / 100 | 0.0463 / 0.0486 | 0.4740 / 0.4705 | 0.6493 / 0.6470 | 0.2986 / 0.2940 | 558 (96.88%) | 18 (7 / 5) | 0.0128 | 21.6s / 22.7s |
| 8 | 9 / 2 | 0.001 / 0.001 | 0.0671 / 0.0509 | 0.4740 / 0.4653 | 0.6493 / 0.6435 | 0.2986 / 0.2870 | 564 (97.92%) | 12 (8 / 3) | 0.0087 | 21.9s / 22.1s |

- **Mean absolute per-fold delta**: `|delta raw BA| = 0.0044`, `|delta Eq. 4| = 0.0030` (`0.30 pp`).
- **Selected-C stability note**: 7 of 9 folds select the exact same `C`; Folds 1 and 5 flip selected `C` because validation kappa on the single validation subject is flat across `C` values (within `0.002–0.005`), yet test balanced accuracy changes by `0.0000` (Fold 1) and `+0.0017` (Fold 5).

### 6.2 Fixed `C = 1.0` Check (Upstream MOABB vs EEGDash `nm000139` Untrimmed)

| Fold | Test / Val Subj | Val Kappa (M / E) | Raw BA (M / E) | Eq. 4 Fig. 5b (M / E) | Test Kappa (M / E) | Agree / 576 (%) | Diff (M-only / E-only ok) | Mean Prob Diff | Probe Time (M / E) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| 0 | 1 / 3 | 0.2755 / 0.2685 | 0.4080 / 0.4236 | 0.6053 / 0.6157 | 0.2106 / 0.2315 | 559 (97.05%) | 17 (3 / 12) | 0.0150 | 2.4s / 2.9s |
| 1 | 2 / 3 | 0.3588 / 0.3542 | 0.2899 / 0.2917 | 0.5266 / 0.5278 | 0.0532 / 0.0556 | 539 (93.58%) | 37 (10 / 11) | 0.0284 | 2.7s / 2.8s |
| 2 | 3 / 2 | 0.0532 / 0.0556 | 0.5191 / 0.5156 | 0.6794 / 0.6771 | 0.3588 / 0.3542 | 558 (96.88%) | 18 (7 / 5) | 0.0212 | 2.8s / 3.0s |
| 3 | 4 / 2 | 0.0301 / 0.0301 | 0.2986 / 0.2986 | 0.5324 / 0.5324 | 0.0648 / 0.0648 | 558 (96.88%) | 18 (4 / 4) | 0.0176 | 2.6s / 3.0s |
| 4 | 5 / 2 | 0.0208 / 0.0231 | 0.2517 / 0.2552 | 0.5012 / 0.5035 | 0.0023 / 0.0069 | 552 (95.83%) | 24 (5 / 7) | 0.0185 | 1.9s / 2.7s |
| 5 | 6 / 2 | 0.0185 / 0.0116 | 0.2951 / 0.2865 | 0.5301 / 0.5243 | 0.0602 / 0.0486 | 549 (95.31%) | 27 (12 / 7) | 0.0239 | 2.4s / 3.5s |
| 6 | 7 / 2 | 0.0208 / 0.0394 | 0.2517 / 0.2604 | 0.5012 / 0.5069 | 0.0023 / 0.0139 | 541 (93.92%) | 35 (8 / 13) | 0.0277 | 2.7s / 3.4s |
| 7 | 8 / 2 | 0.0440 / 0.0324 | 0.4722 / 0.4722 | 0.6481 / 0.6481 | 0.2963 / 0.2963 | 559 (97.05%) | 17 (6 / 6) | 0.0147 | 2.5s / 3.2s |
| 8 | 9 / 2 | 0.0301 / 0.0347 | 0.4861 / 0.4809 | 0.6574 / 0.6539 | 0.3148 / 0.3079 | 566 (98.26%) | 10 (3 / 0) | 0.0103 | 2.4s / 3.3s |

### 6.3 `BAD_ACQ_SKIP`-Trimmed Ablation (MOABB vs EEGDash Trimmed)

Removing the trailing 15-sample (`0.06` s) BDF `BAD_ACQ_SKIP` pad prior to 256 Hz resampling drives prediction agreement to near-identity:

| Fold | Test / Val Subj | Tuned C (M / E-trim) | Tuned Eq. 4 (M / E-trim) | Tuned Agree / 576 (%) | Fixed C=1 Eq. 4 (M / E-trim) | Fixed C=1 Agree / 576 (%) | Fixed C=1 Mean Prob Diff |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| 0 | 1 / 3 | 10 / 10 | 0.6111 / 0.6111 | 576 (100.00%) | 0.6053 / 0.6053 | 576 (100.00%) | 0.0000 |
| 1 | 2 / 3 | 1 / 1 | 0.5266 / 0.5266 | 576 (100.00%) | 0.5266 / 0.5266 | 576 (100.00%) | 0.0000 |
| 2 | 3 / 2 | 10 / 10 | 0.6678 / 0.6678 | 576 (100.00%) | 0.6794 / 0.6794 | 576 (100.00%) | 0.0000 |
| 3 | 4 / 2 | 10 / 10 | 0.5312 / 0.5312 | 576 (100.00%) | 0.5324 / 0.5324 | 576 (100.00%) | 0.0000 |
| 4 | 5 / 2 | 0.001 / 0.001 | 0.5012 / 0.5012 | 576 (100.00%) | 0.5012 / 0.5012 | 576 (100.00%) | 0.0000 |
| 5 | 6 / 2 | 0.1 / 100 | 0.5266 / 0.5463 | 470 (81.60%) | 0.5301 / 0.5301 | 576 (100.00%) | 0.0002 |
| 6 | 7 / 2 | 0.001 / 0.001 | 0.5035 / 0.5023 | 575 (99.83%) | 0.5012 / 0.5046 | 564 (97.92%) | 0.0046 |
| 7 | 8 / 2 | 100 / 100 | 0.6493 / 0.6493 | 576 (100.00%) | 0.6481 / 0.6481 | 576 (100.00%) | 0.0000 |
| 8 | 9 / 2 | 0.001 / 0.001 | 0.6493 / 0.6493 | 576 (100.00%) | 0.6574 / 0.6574 | 576 (100.00%) | 0.0000 |
| **Total** | **9 folds** | **8/9 same C** | **0.5741 / 0.5761** | **5,077 / 5,184 (97.94%)** | **0.5757 / 0.5761** | **5,172 / 5,184 (99.77%)** | **0.0005** |

Under fixed `C = 1.0`, **8 of 9 folds are 576/576 (100.00%) bit-identical** in test predictions. Under tuned `C`, Fold 5 (`val_subject=2`) exhibits an exact tie-break flip (`val_kappa = 0.0324` on both `C = 0.1` and `C = 100`) driven by `1.4e-5` 24-bit BDF quantization differences.

---

## 7. Compute Cost Summary

| Stage | Device / Threads | MOABB `BNCI2014_001` | EEGDash `nm000139` (untrimmed) | EEGDash `nm000139` (trimmed) |
| --- | --- | ---: | ---: | ---: |
| Load + NeuroAtlas preprocessing (108 runs) | CPU (4 BLAS threads) | `19.72 s` | `14.15 s` | `14.47 s` |
| Frozen EEGPT `token_flattening` inference (5,184 trials) | RTX 4070 (`545.59 MiB` peak) | `6.99 s` (`0.78 s/subj`) | `6.93 s` (`0.77 s/subj`) | `6.94 s` (`0.77 s/subj`) |
| 9-fold LOSO linear probe (6-value `C` grid) | CPU (4 BLAS threads) | `198.78 s` (`22.09 s/fold`) | `205.35 s` (`22.82 s/fold`) | `195.98 s` (`21.78 s/fold`) |
| 9-fold LOSO linear probe (fixed `C = 1.0` subset) | CPU (4 BLAS threads) | `22.35 s` (`2.48 s/fold`) | `27.69 s` (`3.08 s/fold`) | `29.04 s` (`3.23 s/fold`) |
| **End-to-end single pipeline (preprocess + GPU embed + 9-fold tuned C)** | **RTX 4070 + 4 CPU threads** | **`225.5 s` (~3.8 min)** | **`226.4 s` (~3.8 min)** | **`217.4 s` (~3.6 min)** |
