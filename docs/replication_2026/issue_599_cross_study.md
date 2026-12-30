# Issue #599 Replication: Bidirectional Cross-Study Motor Imagery Transfer (BCI IV-2a <-> Cho2017)

## Executive Summary

This report tests whether a single EEGDash selection, discontinuity-guarded
preprocessing, and evaluation pipeline transfers a binary left-hand vs.
right-hand motor imagery (MI) classifier in **both directions** between
**BCI Competition IV-2a** (`nm000139`, 9 participants, 22 EEG channels, 250 Hz)
and **Cho2017** (`nm000245`, 52 participants, 64 EEG channels, 512 Hz).

**Headline findings:**

1. **Both datasets carry strong within-study cross-subject MI signal** under the
   locked 22-channel, 4–40 Hz, 128 Hz, `[1, 3)` s pipeline: 5-fold
   subject-grouped cross-validation with 3-seed Braindecode `EEGNet` achieves
   **0.7189 +/- 0.0162** balanced accuracy within `nm000139` (`n = 9`, 95% CI
   `[0.6815, 0.7563]`) and **0.6826 +/- 0.0181** within `nm000245` (`n = 52`,
   95% CI `[0.6462, 0.7190]`).
2. **Metadata audit uncovered a 29.6x empirical signal-amplitude discrepancy**
   despite both datasets reporting volts (`FIFF_UNIT_V`, `channels.tsv` unit
   `V`): median filtered epoch RMS is **3.14 uV** in `nm000139` vs.
   **92.84 uV** in `nm000245`. Under source-only scaling, this gain mismatch
   causes **complete collapse to chance** in one direction for each model family:
   - Raw Log-Power LR (`BCI IV-2a -> Cho2017`): **0.5004 +/- 0.0002** (95% CI
     `[0.5000, 0.5008]`) — saturates to a single class due to the
     `+2 * log(29.6) = +6.78` log-power offset.
   - Source-standardized `EEGNet` (`Cho2017 -> BCI IV-2a`): **0.5000 +/- 0.0000**
     across all 9 participants and all 3 seeds — BCI IV-2a epochs shrink to
     ~0.03 source SDs.
3. **Strictly single-trial scale-invariant normalization** (zero target-dataset
   leakage: channel-centered log band-power for LR, per-trial per-channel
   z-scoring for `EEGNet`) rescues both collapsed directions above chance,
   yielding modest bidirectional transfer:
   - `BCI IV-2a -> Cho2017` (`n = 52`): `Log-Power LR (centered)` =
     **0.5523 +/- 0.0109** (`[0.5304, 0.5742]`), `EEGNet (per-trial)` =
     **0.5518 +/- 0.0083** (`[0.5351, 0.5685]`), `EEGNet (source-channel)` =
     **0.5670 +/- 0.0111** (`[0.5446, 0.5893]`).
   - `Cho2017 -> BCI IV-2a` (`n = 9`): `Log-Power LR (centered)` =
     **0.5432 +/- 0.0137** (`[0.5115, 0.5749]`), `EEGNet (per-trial)` =
     **0.5690 +/- 0.0169** (`[0.5299, 0.6080]`).
4. **Severe cross-study domain shift persists even after removing gain shift**:
   zero-shot cross-study `EEGNet` trails within-study cross-subject `EEGNet` by
   **11.4–11.6 percentage points** on `nm000245` (`0.5518–0.5670` vs.
   `0.6660–0.6826`) and **14.9 percentage points** on `nm000139` (`0.5690` vs.
   `0.7177`), with genuine negative transfer on individual participants (e.g.,
   `nm000245:13` at `0.3600–0.4500`, `nm000139:5` at `0.4861`).
5. **All 12 within-session shuffled-label controls** across both models,
   scaling modes, and transfer/within-study splits land at chance
   (**0.4873–0.5015**), confirming zero data or label leakage.

---

## Reproducible Commands & Environment

- **Code:** [repro_599_cross_study_transfer.py](../../scripts/replication_2026/repro_599_cross_study_transfer.py)
- **Offline tests:** [test_replication_599_cross_study.py](../../tests/unit_tests/test_replication_599_cross_study.py)
- **Software stack:** EEGDash `0.9.1`, MNE `1.14.0.dev300`, Braindecode `2.1.0`,
  PyTorch `2.16.0+cu132`, scikit-learn `1.10.0`, MOABB `1.7.2`
- **Hardware:** NVIDIA GeForce RTX 4070 (12 GiB VRAM)
- **Disk budget:** `nm000139` = 662 MiB (108 BDFs), `nm000245` = 6.8 GiB (52
  BDFs); total = 7.45 GiB, fitting comfortably on local disk so all 61
  participants were evaluated without subsampling.

### Exact Reproduction Commands

```bash
export PYTHONPATH="$PWD"
export EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash
export MNE_DATA=/home/molin/eegdash_swarm_cache/mne_data

# 1. Preprocess all 160 recordings (61 participants) + run Log-Power LR audit
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/molin/.venv-eegdash-swarm/bin/python -u \
  scripts/replication_2026/repro_599_cross_study_transfer.py \
  --cache-dir "$EEGDASH_CACHE_DIR" \
  --preprocessed-cache /tmp/repro_599_epochs.npz \
  --output-json /tmp/repro_599_lr_results.json \
  --skip-eegnet

# 2. Run full bidirectional Log-Power LR + 3-seed GPU EEGNet + all controls
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
flock -w 1800 /tmp/eegdash_gpu.lock \
/home/molin/.venv-eegdash-swarm/bin/python -u \
  scripts/replication_2026/repro_599_cross_study_transfer.py \
  --cache-dir "$EEGDASH_CACHE_DIR" \
  --preprocessed-cache /tmp/repro_599_epochs.npz \
  --output-json /tmp/repro_599_full_results.json \
  --device cuda \
  --seeds 42 43 44 \
  --epochs 60 \
  --patience 15 \
  --batch-size 64

# 3. Fast offline unit & regression tests
/home/molin/.venv-eegdash-swarm/bin/python -m pytest \
  tests/unit_tests/test_replication_599_cross_study.py -v
```

---

## 1. Metadata, Equivalence & Discontinuity Verification

### Canonical 22-Channel Alignment & Units

Every recording in `nm000139` (22 channels natively) and `nm000245` (64
channels natively) was verified to contain all 22 BCI IV-2a channels and was
explicitly reordered to:

```text
Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6,
CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz
```

| Verification Dimension | `nm000139` (BCI IV-2a) | `nm000245` (Cho2017) |
| --- | --- | --- |
| Recordings / Participants | 108 recordings / 9 subjects (2 sessions x 6 runs) | 52 recordings / 52 subjects (1 session x 1 run) |
| Native Sampling Rate | 250.0 Hz | 512.0 Hz |
| Native EEG Channels | 22 (exact canonical set) | 64 (superset of canonical 22) |
| Amplifier / Reference / Line | BrainAmp MR plus / left mastoid / 50 Hz | BioSemi ActiveTwo / CMS/DRL / 60 Hz |
| Declared Units (`channels.tsv` & MNE) | `V` (`FIFF_UNIT_V = 107`) | `V` (`FIFF_UNIT_V = 107`) |
| Filtered Epoch RMS (`4–40 Hz + CAR`) | **3.14 uV** median (range 1.92–6.96 uV) | **92.84 uV** median (range 58.04–216.90 uV) |
| Cue Anchor & Duration | Cue onset, `duration = 4.0 s` | Cue onset (`~2.0 s` into 7 s snippet), `duration = 3.0 s` |
| Participant Handedness (`participants.tsv`) | All 9 `R` (ages 17–26, 4F/5M) | `hand = n/a`, `sex = n/a`, `age = 24.8` placeholder |
| Local `value` -> `trial_type` | `1=feet`, **`2=left_hand`**, `3=right_hand`, `4=tongue` | `1=left_hand`, **`2=right_hand`** |
| Canonical Binary Mapping | `left_hand -> 0`, `right_hand -> 1` | `left_hand -> 0`, `right_hand -> 1` |

> **Critical label-mapping finding:** Local numeric event code `2` denotes
> **opposite hands** across the two datasets (`left_hand` in `nm000139` vs.
> `right_hand` in `nm000245`). `canonicalize_events_table` validates every
> `(value, trial_type)` pair against `EXPECTED_DATASET_VALUE_MAP[dataset_id]`
> and raises `ValueError` on any mismatch before mapping to `left_hand -> 0`
> and `right_hand -> 1`.

### Pre-Filter Discontinuity Guard (`moabb#1340`) & QC Retention

In `nm000245` (converted from MOABB `Cho2017`), each subject's recording
concatenates non-continuous 7-second trial snippets (`[-2, +5)` s around the
cue) with a **500-sample constant zero buffer** (`-2.38e-9 V` after BDF
quantization, `0.9765625 s`) inserted between the `left_hand` block and the
`right_hand` block, plus large DC step jumps across 20-trial run seams (up to
3,153x median sample-to-sample difference). Naive whole-recording 4–40 Hz
bandpass filtering across these seams produces up to **56.5 mV** ringing spikes.

Our guard detects and segments all flat buffers, `BAD_*` annotations, extreme
step jumps (`>= 40x` median per-channel `|diff|`), and concatenated-trial seams
*before* bandpass filtering, and excludes any epoch whose filter-support guard
window `[1.0 - 0.85, 3.0 + 0.85] = [0.15, 3.85]` s after the cue intersects a
discontinuity or boundary.

| Audit Metric | `nm000139` (BCI IV-2a) | `nm000245` (Cho2017) | Combined |
| --- | --- | --- | --- |
| Eligible `left_hand` / `right_hand` events before QC | **2,592** (1,296 / 1,296) | **10,520** (5,260 / 5,260) | **13,112** |
| Retained participants | 9 / 9 (100%) | 52 / 52 (100%) | 61 / 61 (100%) |
| Retained epochs after QC | **2,582** (99.61%) | **10,151** (96.49%) | **12,733** |
| Excluded epochs (`discontinuity_or_padding_within_filter_guard`) | 10 (0.39%) | 369 (3.51%) | 379 |
| Detected flat-padding spans (total samples) | 113 (1,976 samples) | **52 (26,000 = 52 x 500 samples)** | 165 |
| Detected `BAD_*` spans (`BAD_ACQ_SKIP`) | 108 (tail of every BDF) | 0 | 108 |
| Recordings flagged as concatenated trials | 0 / 108 | **52 / 52 (100%)** | 52 / 160 |
| Min retained trials per participant (left / right) | 143 / 142 (`nm000139:4`) | 65 / 64 (`nm000245:23`) | — |

Three `nm000245` participants (`sub-7`, `sub-9`, `sub-46`) contribute 240
eligible trials each (`49 * 200 + 3 * 240 = 10,520`). Largest per-subject QC
exclusions in `nm000245` occurred in `sub-23` (71/200), `sub-29` (53/200),
`sub-7` (30/240), `sub-35` (30/200), and `sub-36` (29/200) due to high-amplitude
interior step artifacts; all 52 participants remained class-balanced.

---

## 2. Locked Common Input Pipeline & Split Manifests

1. Pick and reorder to the 22 canonical BCI IV-2a channels; verify volts.
2. Canonicalize `left_hand -> 0`, `right_hand -> 1` from verified `events.tsv`.
3. Detect flat buffers, `BAD_*` spans, step discontinuities, and concatenated
   trial seams *before* filtering.
4. Apply instantaneous common average reference (CAR) across the 22 channels.
5. Apply zero-phase 4–40 Hz FIR bandpass (`firwin`, `l_trans_bandwidth = 2.0 Hz`)
   and resample to 128 Hz strictly within each clean continuous segment.
6. Extract `[1, 3)` s post-cue epochs (`shape = (N, 22, 256)`) and reset
   metadata indices (`RangeIndex(0, N)`).
7. **Zero-leakage split manifests:** Participants are keyed as
   `"{dataset}:{subject}"` (preventing collisions between shared numeric IDs
   `1..9`). `verify_disjoint_manifests` asserts **0 participant overlap** and
   **0 recording (`bidspath`) overlap** across train, validation, and test
   splits:
   - `BCI IV-2a -> Cho2017`: source `nm000139` (9 participants, 108 recordings;
     5-fold source GroupKFold for LR `C` tuning; ~7 train / 2 val split per
     seed for `EEGNet` early stopping) -> target `nm000245` (52 held-out
     participants, 52 recordings).
   - `Cho2017 -> BCI IV-2a`: source `nm000245` (52 participants, 52 recordings;
     5-fold source GroupKFold for LR `C` tuning; ~42 train / 10 val split per
     seed for `EEGNet` early stopping) -> target `nm000139` (9 held-out
     participants, 108 recordings).
   - Within-study controls: 5-fold subject-grouped CV (`GroupKFold(n_splits=5)`)
     providing strictly unseen out-of-fold predictions for all 9 `nm000139` and
     all 52 `nm000245` participants.

---

## 3. Measured Results

All metrics are **per-participant balanced accuracy** (averaged across 3 seeds
`42, 43, 44` per participant first for `EEGNet`), summarized across target
participants as `mean +/- SEM` with two-sided Student-t 95% confidence
intervals. Preprocessing all 160 BDF recordings from disk took **438.2 s** on
CPU; total modeling + evaluation runtime from preprocessed cache on RTX 4070
was **480.9 s**.

### A. Cross-Study Transfer (Both Directions)

| Model & Scaling | Direction | Target `n` | Mean +/- SEM | SD | 95% CI | Median | Range `[min, max]` | Seed Means (`42 / 43 / 44`) | Compute |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| `Log-Power LR (raw)` | `BCI IV-2a -> Cho2017` | 52 | **0.5004 +/- 0.0002** | 0.0014 | `[0.5000, 0.5008]` | 0.5000 | `[0.5000, 0.5057]` | `C=0.1` | 5.4 s |
| `Log-Power LR (centered)` | `BCI IV-2a -> Cho2017` | 52 | **0.5523 +/- 0.0109** | 0.0787 | `[0.5304, 0.5742]` | 0.5586 | `[0.3600, 0.7063]` | `C=0.01` | 5.0 s |
| `EEGNet (source-channel)` | `BCI IV-2a -> Cho2017` | 52 | **0.5670 +/- 0.0111** | 0.0803 | `[0.5446, 0.5893]` | 0.5406 | `[0.3750, 0.8174]` | `0.5712 / 0.5689 / 0.5608` | 7.8 s |
| `EEGNet (per-trial)` | `BCI IV-2a -> Cho2017` | 52 | **0.5518 +/- 0.0083** | 0.0600 | `[0.5351, 0.5685]` | 0.5433 | `[0.4500, 0.7333]` | `0.5521 / 0.5592 / 0.5440` | 8.2 s |
| `Log-Power LR (raw)` | `Cho2017 -> BCI IV-2a` | 9 | **0.5341 +/- 0.0083** | 0.0249 | `[0.5150, 0.5533]` | 0.5278 | `[0.5035, 0.5672]` | `C=0.001` | 5.8 s |
| `Log-Power LR (centered)` | `Cho2017 -> BCI IV-2a` | 9 | **0.5432 +/- 0.0137** | 0.0412 | `[0.5115, 0.5749]` | 0.5512 | `[0.4825, 0.6053]` | `C=0.001` | 3.5 s |
| `EEGNet (source-channel)` | `Cho2017 -> BCI IV-2a` | 9 | **0.5000 +/- 0.0000** | 0.0000 | `[0.5000, 0.5000]` | 0.5000 | `[0.5000, 0.5000]` | `0.5000 / 0.5000 / 0.5000` | 32.4 s |
| `EEGNet (per-trial)` | `Cho2017 -> BCI IV-2a` | 9 | **0.5690 +/- 0.0169** | 0.0508 | `[0.5299, 0.6080]` | 0.5799 | `[0.4861, 0.6363]` | `0.5670 / 0.5682 / 0.5717` | 24.6 s |

### B. Within-Study Cross-Subject Controls (5-Fold GroupKFold)

| Model & Scaling | Dataset | `n` | Mean +/- SEM | SD | 95% CI | Median | Range `[min, max]` | Seed Means (`42 / 43 / 44`) | Compute |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: |
| `Log-Power LR (raw)` | `nm000139` (BCI IV-2a) | 9 | **0.5369 +/- 0.0104** | 0.0311 | `[0.5130, 0.5608]` | 0.5440 | `[0.4792, 0.5813]` | — | 2.8 s |
| `Log-Power LR (centered)` | `nm000139` (BCI IV-2a) | 9 | **0.5226 +/- 0.0109** | 0.0328 | `[0.4974, 0.5478]` | 0.5271 | `[0.4757, 0.5600]` | — | 0.6 s |
| `EEGNet (source-channel)` | `nm000139` (BCI IV-2a) | 9 | **0.7189 +/- 0.0162** | 0.0487 | `[0.6815, 0.7563]` | 0.7234 | `[0.6518, 0.8241]` | `0.6906 / 0.7314 / 0.7348` | 31.1 s |
| `EEGNet (per-trial)` | `nm000139` (BCI IV-2a) | 9 | **0.7177 +/- 0.0158** | 0.0473 | `[0.6813, 0.7541]` | 0.7310 | `[0.6412, 0.7847]` | `0.6852 / 0.7419 / 0.7258` | 28.9 s |
| `Log-Power LR (raw)` | `nm000245` (Cho2017) | 52 | **0.5820 +/- 0.0121** | 0.0871 | `[0.5578, 0.6063]` | 0.5786 | `[0.4562, 0.8892]` | — | 5.8 s |
| `Log-Power LR (centered)` | `nm000245` (Cho2017) | 52 | **0.5815 +/- 0.0122** | 0.0880 | `[0.5570, 0.6060]` | 0.5716 | `[0.4507, 0.9043]` | — | 4.6 s |
| `EEGNet (source-channel)` | `nm000245` (Cho2017) | 52 | **0.6826 +/- 0.0181** | 0.1307 | `[0.6462, 0.7190]` | 0.6577 | `[0.4923, 0.9850]` | `0.6816 / 0.6845 / 0.6818` | 108.3 s |
| `EEGNet (per-trial)` | `nm000245` (Cho2017) | 52 | **0.6660 +/- 0.0177** | 0.1274 | `[0.6306, 0.7015]` | 0.6480 | `[0.4865, 0.9667]` | `0.6643 / 0.6605 / 0.6733` | 142.1 s |

### C. Within-Session Shuffled-Label Controls (Leakage Verification)

| Model & Scaling | Condition | `n` | Mean +/- SEM | 95% CI | Compute |
| --- | --- | ---: | --- | --- | ---: |
| `Log-Power LR (raw)` | `shuffled BCI IV-2a -> Cho2017` | 52 | `0.5000 +/- 0.0000` | `[0.5000, 0.5000]` | 4.4 s |
| `Log-Power LR (raw)` | `shuffled Cho2017 -> BCI IV-2a` | 9 | `0.4878 +/- 0.0050` | `[0.4763, 0.4993]` | 6.5 s |
| `Log-Power LR (raw)` | `shuffled within BCI IV-2a` | 9 | `0.4891 +/- 0.0056` | `[0.4762, 0.5020]` | 2.4 s |
| `Log-Power LR (raw)` | `shuffled within Cho2017` | 52 | `0.5015 +/- 0.0042` | `[0.4932, 0.5099]` | 3.9 s |
| `Log-Power LR (centered)` | `shuffled BCI IV-2a -> Cho2017` | 52 | `0.4955 +/- 0.0046` | `[0.4863, 0.5046]` | 1.4 s |
| `Log-Power LR (centered)` | `shuffled Cho2017 -> BCI IV-2a` | 9 | `0.4989 +/- 0.0069` | `[0.4830, 0.5147]` | 1.1 s |
| `Log-Power LR (centered)` | `shuffled within BCI IV-2a` | 9 | `0.4901 +/- 0.0063` | `[0.4756, 0.5047]` | 0.6 s |
| `Log-Power LR (centered)` | `shuffled within Cho2017` | 52 | `0.4976 +/- 0.0044` | `[0.4888, 0.5063]` | 1.9 s |
| `EEGNet (source-channel)` | `shuffled BCI IV-2a -> Cho2017` | 52 | `0.4981 +/- 0.0023` | `[0.4936, 0.5027]` | 5.5 s |
| `EEGNet (source-channel)` | `shuffled Cho2017 -> BCI IV-2a` | 9 | `0.5008 +/- 0.0016` | `[0.4970, 0.5045]` | 14.4 s |
| `EEGNet (per-trial)` | `shuffled BCI IV-2a -> Cho2017` | 52 | `0.4953 +/- 0.0026` | `[0.4902, 0.5005]` | 4.5 s |
| `EEGNet (per-trial)` | `shuffled Cho2017 -> BCI IV-2a` | 9 | `0.4873 +/- 0.0062` | `[0.4731, 0.5016]` | 16.1 s |

---

## 4. Per-Participant Breakdown

### All 9 `nm000139` (BCI IV-2a) Participants (`Cho2017 -> BCI IV-2a`)

| Participant | LR Raw | LR Centered | `EEGNet` Source-Ch | `EEGNet` Per-Trial (3-seed) | Within-BCI2a `EEGNet` Per-Trial |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nm000139:1` | 0.5653 | 0.6053 | 0.5000 | **0.6363** | 0.7487 |
| `nm000139:2` | 0.5069 | 0.5139 | 0.5000 | 0.5382 | 0.7257 |
| `nm000139:3` | 0.5568 | 0.5512 | 0.5000 | **0.6186** | 0.7310 |
| `nm000139:4` | 0.5174 | 0.5654 | 0.5000 | 0.5908 | 0.6412 |
| `nm000139:5` | 0.5174 | 0.4931 | 0.5000 | 0.4861 | 0.6655 |
| `nm000139:6` | 0.5035 | 0.4825 | 0.5000 | 0.5280 | 0.7494 |
| `nm000139:7` | 0.5449 | 0.5331 | 0.5000 | 0.5293 | 0.7410 |
| `nm000139:8` | 0.5278 | 0.5590 | 0.5000 | 0.5799 | 0.7847 |
| `nm000139:9` | 0.5672 | 0.5854 | 0.5000 | **0.6135** | 0.6718 |

### `nm000245` (Cho2017, `n = 52`) Distribution (`BCI IV-2a -> Cho2017`)

| Model & Scaling | `< 0.50` | `>= 0.55` | `>= 0.60` | Lowest Participant | Highest Participant |
| --- | ---: | ---: | ---: | --- | --- |
| `Log-Power LR (raw)` | 0 / 52 | 0 / 52 | 0 / 52 | `nm000245:1` (`0.5000`) | `nm000245:36` (`0.5057`) |
| `Log-Power LR (centered)` | 15 / 52 | 27 / 52 | 16 / 52 | `nm000245:13` (`0.3600`) | `nm000245:36` (`0.7063`) |
| `EEGNet (source-channel)` | 6 / 52 | 24 / 52 | 13 / 52 | `nm000245:13` (`0.3750`) | `nm000245:14` (`0.8174`) |
| `EEGNet (per-trial)` | 9 / 52 | 23 / 52 | 10 / 52 | `nm000245:13` (`0.4500`) | `nm000245:3` (`0.7333`) |

---

## 5. Discussion of Domain Shift, Failure Modes & Limitations

1. **Amplitude/gain scale shift (~29.6x) despite matching BIDS units (`V`):**
   Checking physical voltage units in headers alone (`FIFF_UNIT_V`, `units = V`)
   was *not* sufficient to guarantee matched signal amplitudes across studies.
   After identical 22-channel CAR and 4–40 Hz filtering, `nm000245` exhibits
   92.84 uV median epoch RMS vs. 3.14 uV in `nm000139`. Without single-trial
   scale normalization, source-standardized classifiers suffered catastrophic
   asymmetric failure (`0.5004` for raw Log-Power LR on `BCI IV-2a -> Cho2017`;
   `0.5000` for source-standardized `EEGNet` on `Cho2017 -> BCI IV-2a`).
2. **Acquisition, montage, and paradigm differences:**
   - *Hardware & referencing:* BrainAmp MR plus (left-mastoid reference, 50 Hz
     line, 250 Hz, 22-channel custom cap) vs. BioSemi ActiveTwo (CMS/DRL, 60 Hz
     line, 512 Hz, 64-channel 10-05 cap). Even after projecting onto the 22
     shared channel labels and applying 22-channel CAR, sensor impedance noise
     and exact cap geometry differ across laboratories.
   - *Task & cue protocol:* BCI IV-2a interleaves four classes (`left_hand`,
     `right_hand`, `feet`, `tongue`) in continuous 6-run sessions with 4 s arrow
     cues, whereas Cho2017 instructs kinesthetic finger-to-thumb tapping over 3 s
     trials concatenated into separate left-hand and right-hand blocks.
   - *Cohort & handedness heterogeneity:* BCI IV-2a contains 9 right-handed
     participants; Cho2017 contains 52 participants (reported in the original
     paper as 50 right-handed, 2 left-handed, though `participants.tsv` in
     `nm000245` stores `hand = n/a` and cohort-mean `age = 24.8` for all rows).
     Consistent below-chance transfer on specific individuals (e.g.,
     `nm000245:13` across all scale-normalized models) reflects genuine
     inter-individual spatial/lateralization shift rather than pipeline leakage.
3. **Asymmetry of source sample size vs. representation capacity:**
   Within-study `EEGNet` outperforms Log-Power LR by ~18 pp on `nm000139`
   (`0.718` vs. `0.537`) and ~10 pp on `nm000245` (`0.683` vs. `0.582`), showing
   that spatiotemporal convolutional filters capture much richer within-dataset
   structure than simple mu/beta log band-power. Under zero-shot cross-study
   transfer, however, most of `EEGNet`'s extra within-study advantage
   evaporates (`0.552–0.569` vs. `0.543–0.552` for centered Log-Power LR),
   confirming that deep end-to-end filters overfit study-specific acquisition
   and paradigm signatures without target adaptation or multi-study training.
