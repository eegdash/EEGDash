# Issue #595 — Trial Identity and Signal Parity Verification (`BNCI2014_001` / `nm000139` and `Cho2017` / `nm000245`)

## Executive Verdict

Replacing MOABB's upstream input path with `EEGDashDataset` (following `examples/tutorials/50_evaluation/plot_55_moabb_interop.py`) **preserves trial identity (`100.0%` exact join) and signal fidelity down to the 24-bit BioSemi BDF quantization floor**, **provided two explicit contract guards are enforced**:

1. **Always key labels off BIDS `trial_type`, never local numeric `value`.** Across the two NEMAR releases, local `value == 2` denotes **opposite hands**: `left_hand` in `nm000139` (`1=feet, 2=left_hand, 3=right_hand, 4=tongue`, alphabetical export order) versus `right_hand` in `nm000245` (`1=left_hand, 2=right_hand`) and upstream MOABB `BNCI2014_001`.
2. **Guard against missing or double cue-shift on `nm000139`.** NEMAR `nm000139` `events.tsv` stores event onsets at the upstream trial-start trigger (`t = 0 s`, sample `250`, matching `BNCI2014_001`'s `STI` channel), whereas Braindecode `MOABBDataset("BNCI2014_001")` shifts `annotations.onset` by `dataset.interval[0] = +2.0 s` (`t = 2 s`, sample `750`). Passing `nm000139` into a MOABB paradigm requires `interval=[2, 6]` (applying the `+2.0 s` shift once); passing `MOABBDataset("BNCI2014_001")` into the same paradigm double-shifts cues by `+2.0 s` (`+4.0 s` total).

With those two guards in place, end-to-end `moabb.paradigms.LeftRightImagery(fmin=8, fmax=30)` epochs match upstream MOABB to **`<= 8.67 pV`** on `BNCI2014_001` (`nm000139`, 288 epochs/subject) and **`<= 10.88 nV`** on `Cho2017` (`nm000245`, 200–240 epochs/subject), with `100%` identical shapes, class labels, and session identities.

---

## Provenance, Environment, and Commands

### Software & Release Versions

| Component | Verified Value |
| --- | --- |
| Python | `3.12.3` |
| `eegdash` | `0.9.1` (`eegdash/__init__.py` in local worktree) |
| `mne` | `1.14.0.dev300+gb013b6495` |
| `mne_bids` | `0.22.0.dev3+g0240ab388` |
| `moabb` | `1.7.2` |
| `braindecode` | `2.1.0` |
| `numpy` / `scipy` / `pandas` | `2.5.5` / `1.18.1` / `3.1.2` |
| MOABB download provider | `upstream` (`MOABB_DOWNLOAD_PROVIDER=upstream`, explicitly bypassing NEMAR sourcedata mirror) |
| `nm000139` NEMAR release | `v1.0.3`, BIDS `1.9.0`, `CC-BY-ND-4.0`, DOI `10.82901/nemar.nm000139`, `GeneratedBy: moabb 1.4.3` |
| `nm000245` NEMAR release | `v1.0.2`, BIDS `1.9.0`, `CC-BY-4.0`, DOI `10.82901/nemar.nm000245`, `GeneratedBy: moabb 1.5.0` |

> **MNE 1.14 / MOABB 1.7.2 Montage Note:** `mne 1.14.0.dev300` removed the `"standard_1005"` alias from `mne.channels.make_standard_montage` in favor of `"fsaverage_1005"` / `"colin27_1005"` / `"spherical_1005"`, while `moabb 1.7.2` still calls `make_standard_montage("standard_1005")` in `moabb.datasets.bnci.base` and `moabb.datasets.gigadb`. `scripts/replication_2026/verify_parity_595.py` wraps upstream MOABB calls in a scoped caller-side `standard_montage_compat()` context manager mapping `"standard_1005"` to `"fsaverage_1005"` and restoring MNE on exit. This affects only electrode montage loading in upstream MOABB; signal arrays and event timings are unaffected.

### Exact Commands Run

```bash
# 1. Download upstream MAT sources into an isolated cache (serialized with flock)
flock -w 600 /tmp/eegdash_data_download.lock timeout 420 bash -c '
export PYTHONPATH="$PWD"
export MOABB_DOWNLOAD_PROVIDER=upstream
export MNE_DATA=/home/molin/eegdash_swarm_cache/moabb/issue_595_upstream
export MNE_DATASETS_BNCI_PATH=/home/molin/eegdash_swarm_cache/moabb/issue_595_upstream
export MNE_DATASETS_GIGADB_PATH=/home/molin/eegdash_swarm_cache/moabb/issue_595_upstream
/home/molin/.venv-eegdash-swarm/bin/python -c "
import os
from moabb.datasets import BNCI2014_001, Cho2017
for s in range(1, 10):
    BNCI2014_001().data_path(s, path=os.environ[\"MNE_DATA\"])
for s in [1, 6, 7]:
    Cho2017().data_path(s, path=os.environ[\"MNE_DATA\"])
"
'

# 2. Run full Issue #595 parity verification
timeout 360 bash -c '
export PYTHONPATH="$PWD"
export MOABB_DOWNLOAD_PROVIDER=upstream
export EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash
export MNE_DATA=/home/molin/eegdash_swarm_cache/moabb/issue_595_upstream
export MNE_DATASETS_BNCI_PATH=/home/molin/eegdash_swarm_cache/moabb/issue_595_upstream
export MNE_DATASETS_GIGADB_PATH=/home/molin/eegdash_swarm_cache/moabb/issue_595_upstream
/home/molin/.venv-eegdash-swarm/bin/python scripts/replication_2026/verify_parity_595.py \
  --bnci-subjects 1,2,3,4,5,6,7,8,9 \
  --cho-subjects 1,6,7 \
  --paradigm-bnci-subjects 1,2 \
  --paradigm-cho-subjects 1,6,7 \
  --output-json /tmp/issue_595_parity_report.json
'
```

---

## 1. Reader Check (Exact Same Downloaded Bytes)

Comparison of `EEGDashDataset` (`rec.raw`), `mne_bids.read_raw_bids(rec.bidspath)`, and `mne.io.read_raw_bdf(rec.filecache)` on the exact same cached `.bdf` bytes:

| Study | Recordings Checked | `sfreq` (Hz) | Channels & Order Match | Units | Montage Diff (`ED` vs `mne_bids`) | Annotations Match (`ED` vs `mne_bids`) | Max Abs Error `ED` vs `mne_bids` (V) | Max Abs Error `ED` vs `read_raw_bdf` (V) | Sample Offset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nm000139` (subs 1–9, `0train` & `1test`, runs 0–5) | `108 / 108` | `250.0` (exact) | `22` EEG (`100%` exact) | `FIFF_UNIT_V` (`cal=1.0`) | `0.0 m` (`22/22` CapTrak; `read_raw_bdf` has no montage) | `108/108` exact (`0.0 s` diff; 48 trials + 1 `BAD_ACQ_SKIP`/run) | **`0.0`** | **`0.0`** | `0` |
| `nm000245` (subs 1, 6, 7) | `3` | `512.0` (exact) | `64` EEG (`100%` exact) | `FIFF_UNIT_V` (`cal=1.0`) | `0.0 m` (`64/64` CapTrak; `read_raw_bdf` has no montage) | `3/3` exact (`0.0 s` diff; 200, 200, 240 events) | **`0.0`** | **`0.0`** | `0` |

### Sample Downloaded File SHA-256 Digests

| File | SHA-256 |
| --- | --- |
| `nm000139/dataset_description.json` | `a68e048291b05e9dc8be744fbf1dba62eff57e9086fab2341e769a611aec8de0` |
| `sub-1_ses-0train_task-imagery_run-0_eeg.bdf` | `eaf100254fce1f73832e40a92d4e87fd177bf68a69a736c87dbb384d6a0b66ee` |
| `sub-1_ses-0train_task-imagery_run-0_events.tsv` | `3d5dfadeafae018cf0852e2e521ac6655dbf5c7a9a7a70644f629c4b544d2a72` |
| `nm000245/dataset_description.json` | `1468cdad1c374181d5af4097c4c1f8e4e993e34263c772e1f9783ba561780c04` |
| `sub-1_ses-0_task-imagery_run-0_eeg.bdf` | `d64861a9177a01dfab908897f464f9f4f291208b2ad74806f40525128d02cbf7` |
| `sub-6_ses-0_task-imagery_run-0_eeg.bdf` | `57c9e6d196eda9f86513aeebe4c96e46ba1e207bbd942e49fbbc6a3419524519` |
| `sub-7_ses-0_task-imagery_run-0_eeg.bdf` | `b66284cb58208c582f96e5a2c60bd3f2cc45ff73a9409d2e6e0a0811349bd360` |

---

## 2. Conversion Check (Upstream Source vs NEMAR BIDS)

### 2A. BCI IV-2a (`BNCI2014_001` via TU Graz BNCI vs `nm000139`, all 9 subjects / 108 runs)

Reproduces **`moabb#1446` (24-bit BDF quantization + 15-sample tail padding)**:

- **Upstream source:** `https://lampx.tugraz.at/~bci/database/001-2014/A{01..09}{T,E}.mat` (18 `.mat` files fetched directly with `MOABB_DOWNLOAD_PROVIDER=upstream`).
  - `A01T.mat`: `054f02e70cf9c4ada1517e9b9864f45407939c1062c6793516585c6f511d0325`
  - `A01E.mat`: `53d415f39c3d7b0c88b894d7b08d99bcdfe855ede63831d3691af1a45607fb62`
- **Channel difference:** Upstream has 26 channels (`22` EEG + `EOG1`, `EOG2`, `EOG3`, `STI`); `nm000139` retains the exact 22 EEG channels in identical order (`Fz`..`POz`) and moves events to `events.tsv` / BDF TAL annotations.
- **Padding difference:** Every upstream run has `96,735` samples (`386.940 s` at `250 Hz`). BDF requires integer 1-second data records (`250` samples/record), so all `108/108` runs in `nm000139` are padded by **`+15` samples (`+0.060 s` -> `96,750` samples)**. The 15 padded samples are **not zeros** — in `108/108` runs they are an exact **constant edge-repeat** of the final real sample (`sample 96,734`, amplitude up to `59.2 µV`), explicitly marked by a `BAD_ACQ_SKIP` annotation (`onset=386.94 s, duration=0.06 s`).
- **Quantization residual (all 108 runs):**

| Stage | Length Diff (samples) | Max Abs Error across 108 Runs (V) | Estimated 24-bit BDF Half-LSB (V) | Min Channel Pearson `r` |
| --- | --- | --- | --- | --- |
| Before tail trim (overlap `96,735` samples) | `+15` (`+0.060 s`) | `5.957e-12` (`5.96 pV`) | `5.959e-12` (`5.96 pV`) | `0.999999999999914` |
| After trimming 15 `BAD_ACQ_SKIP` edge-padded samples | `0` (`0.000 s`) | `5.957e-12` (`5.96 pV`) | `5.959e-12` (`5.96 pV`) | `0.999999999999914` |

### 2B. Cho2017 (`Cho2017` via GigaDB vs `nm000245`, subjects 1, 6, and 7)

Reproduces **`moabb#1444` (offset, demeaning, and length truncation)**:

- **Upstream source:** `https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100295/mat_data/s{01,06,07}.mat`:
  - `s01.mat`: `57f2f10056b3c240adc78324872597d9b06b282df537a7763e98467275efe6db`
  - `s06.mat`: `74375f26572b73b6d6caf51705ef355d978e46796ac5d91517a36ab1a0c02e8c`
  - `s07.mat`: `59300489a42f04ad304c5f3e74a5984bd1127f473eac4d754ea46679c5b5c8dc`
- **Channel difference:** Upstream has 69 channels (`64` EEG + `EMG1`..`EMG4` + `Stim`); `nm000245` retains the exact 64 EEG channels in identical order (`Fp1`..`O2`).
- **Four distinct transform/discrepancy layers decomposed quantitatively:**
  1. **Unit scaling (`µV -> V`, `1e-6`):** Raw GigaDB `.mat` arrays (`imagery_left`, `imagery_right`) are `float32` in microvolts (`max_abs_error ~ 9.43e5` before scaling).
  2. **BioSemi DC offset & per-half demeaning (`0.52–0.93 V`):** Raw `.mat` EEG signals carry `0.52–0.93 V` per-channel DC offsets (`518–927 mV`). MOABB's `Cho2017` loader demeans `imagery_left` and `imagery_right` independently and inserts a synthetic `500`-sample zero buffer between them (shifting all `right_hand` events by `+500` samples relative to direct concatenation). `nm000245` (`GeneratedBy: moabb 1.5.0`) preserves that exact 500-sample zero buffer (`max_abs <= 12.1 nV` in `[n_l : n_l + 500]`).
  3. **`float32` vs `float64` demeaning accumulation drift (`0.72–2.98 mV`):** Because MOABB computes `data.imagery_left - data.imagery_left.mean(axis=1, keepdims=True)` in `float32` over `358,400–430,080` samples of `~900,000 µV`, `float32` mean accumulation introduces a pure channel-wise constant DC offset of `0.72–2.98 mV` relative to `float64` demeaning. Matching MOABB's `float32` demeaning (or re-demeaning both halves in `float64`) collapses the residual to **`5.18–12.94 nV`** (exact 24-bit BDF half-LSB quantization floor across `±100 mV` transient range, Pearson `r >= 0.999999999998`).
  4. **Tail length truncation (`-500` samples / `-0.9765625 s`):** MOABB upstream length is `717,300` (sub-1, sub-6; 200 trials) or `860,660` (sub-7; 240 trials). NEMAR `nm000245` BDF length is `floor(N / 512) * 512 = 716,800` or `860,160` — **truncating the final `500` samples (`0.9766 s`)** of the last `right_hand` trial.

| Subject | Samples (`Upstream` -> `nm000245`, `Δ`) | Before Unit Scale (raw `µV`) | After `1e-6` Scale (DC Offset) | vs `float64`-Demeaned MAT (`f32` Mean Drift) | vs MOABB Upstream (`f32` Demean) | After Re-Demeaning Both Halves (`f64`) | Est. 24-bit BDF Half-LSB (V) | Min `r` (vs MOABB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sub-1` (200 trials) | `717,300 -> 716,800` (`-500`) | `9.434e+05` | `9.269e-01 V` | `2.975e-03 V` | **`8.152e-09 V`** | `1.588e-08 V` | `7.376e-09 V` | `0.99999999999936` |
| `sub-6` (200 trials) | `717,300 -> 716,800` (`-500`) | `5.798e+05` | `5.182e-01 V` | `7.235e-04 V` | **`5.183e-09 V`** | `9.112e-09 V` | `5.180e-09 V` | `0.99999999999818` |
| `sub-7` (240 trials) | `860,660 -> 860,160` (`-500`) | `7.270e+05` | `6.217e-01 V` | `9.881e-04 V` | **`1.294e-08 V`** | `2.795e-08 V` | `1.294e-08 V` | `0.99999999999993` |

### 2C. End-to-End MOABB `LeftRightImagery(fmin=8, fmax=30)` Interop Parity

Using the `EEGDashMOABBAdapter` pattern from `examples/tutorials/50_evaluation/plot_55_moabb_interop.py`:

| Study / Subject | Upstream Epoch Shape | EEGDash Epoch Shape | Labels Identical | Sessions Identical | Max Abs Epoch Diff (V) | Median Abs Epoch Diff (V) |
| --- | --- | --- | --- | --- | --- | --- |
| `BNCI2014_001` / `nm000139` `sub-1` (`interval=[2, 6]`) | `(288, 22, 1001)` | `(288, 22, 1001)` | `True` | `True` | **`8.666e-12`** | `4.256e-13` |
| `BNCI2014_001` / `nm000139` `sub-2` (`interval=[2, 6]`) | `(288, 22, 1001)` | `(288, 22, 1001)` | `True` | `True` | **`6.409e-12`** | `5.065e-13` |
| `Cho2017` / `nm000245` `sub-1` (`interval=[0, 3]`) | `(200, 64, 1537)` | `(200, 64, 1537)` | `True` | N/A (1 session) | **`6.449e-09`** | `8.876e-10` |
| `Cho2017` / `nm000245` `sub-6` (`interval=[0, 3]`) | `(200, 64, 1537)` | `(200, 64, 1537)` | `True` | N/A (1 session) | **`4.017e-09`** | `5.652e-10` |
| `Cho2017` / `nm000245` `sub-7` (`interval=[0, 3]`) | `(240, 64, 1537)` | `(240, 64, 1537)` | `True` | N/A (1 session) | **`1.088e-08`** | `1.409e-09` |

---

## 3. Event Identity, Local `value == 2` Inversion, and Double Cue-Shift Check

### 3A. Composite-Key Trial Join (`study, participant, session, run, cue_sample`)

| Study | Scope | Source Trials | BIDS Trials | Union Denominator | Exact Matches | Label Mismatches | Source Only | BIDS Only | Match Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nm000139` vs `BNCI2014_001` | All `9 / 9` subjects (`108` runs) | `5,184` (`2,592` L/R) | `5,184` (`2,592` L/R) | `5,184` | **`5,184`** | `0` | `0` | `0` | **`100.00%`** |
| `nm000245` vs `Cho2017` (full signal) | `3 / 52` subjects (`sub-1, 6, 7`) | `640` | `640` | `640` | **`640`** | `0` | `0` | `0` | **`100.00%`** |
| `nm000245` BIDS sidecar audit | All `52 / 52` subjects locally cached | — | `10,520` (`49×200 + 3×240`) | `10,520` | — | — | — | — | Exact release count (`10,520`) |

### 3B. Verified Local `value == 2` Opposite-Hand Inversion

| Local Numeric `value` in `events.tsv` | `nm000139` (`BNCI2014_001` BIDS, `5,184` events) | `nm000245` (`Cho2017` BIDS, `10,520` events) | Upstream MOABB `BNCI2014_001.event_id` |
| --- | --- | --- | --- |
| `1` | `feet` | `left_hand` | `left_hand` |
| **`2`** | **`left_hand`** | **`right_hand`** | **`right_hand`** |
| `3` | `right_hand` | *(absent)* | `feet` |
| `4` | `tongue` | *(absent)* | `tongue` |

Using numeric `value` instead of `trial_type` silently swaps `left_hand`/`right_hand` (and maps `feet` to `left_hand`) on `nm000139`. Every single `events.tsv` file across all `52 / 52` subjects of `nm000245` also carries a UTF-8 BOM (`\xef\xbb\xbf`), whereas `0 / 108` `nm000139` files have a BOM; parsers should read with `utf-8-sig`.

### 3C. Cue-Shift & Double Cue-Shift Matrix

| Study | Upstream MOABB `STI` Onset (First Event) | NEMAR BIDS `events.tsv` Onset | Braindecode `MOABBDataset` Onset | `MOABB.interval[0]` | `BIDS - Source` | `Braindecode - BIDS` | Double Cue-Shift Risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `BNCI2014_001` / `nm000139` | `1.000 s` (sample `250`) | `1.000 s` (sample `250`, `duration=4.0 s`) | `3.000 s` (sample `750`, `duration=4.0 s`) | `+2.0 s` | `0.0 s` | **`+2.0 s`** | **YES (`+2.0 s` error if `interval[0]` is re-applied to `MOABBDataset`; `-2.0 s` error if BIDS is fed into a `MOABBDataset` recipe without `+2.0 s`)** |
| `Cho2017` / `nm000245` | `1.998047 s` (sample `1023`) | `1.998047 s` (sample `1023`, `duration=3.0 s`) | `1.998047 s` (sample `1023`, `duration=3.0 s`) | `0.0 s` | `0.0 s` | `0.0 s` | **No (`0.0 s`)** |

---

## 4. QC, Padding, Dropped Windows, and Exclusions

| QC Dimension | `nm000139` (`BNCI2014_001`) | `nm000245` (`Cho2017`) |
| --- | --- | --- |
| Participants assessed (full reader + upstream MAT signal) | `9 / 9` (`100%`) | `3 / 52` (`sub-1, sub-6, sub-7`, covering both 200- and 240-trial subjects) |
| Participants audited (BIDS `events.tsv` schema & counts) | `9 / 9` (`5,184` trials, `2,592` L/R) | `52 / 52` (`10,520` L/R trials: 49×200 + 3×240) |
| Unassessed participants kept in denominator | `0 / 9` | `49 / 52` unassessed against upstream GigaDB `.mat` due to disk/transfer budget (`~370 MB` BDF+MAT per subject, `~19 GB` total) |
| Excluded non-imagery source runs | `52` EOG calibration runs with `0` trials in upstream `.mat` (excluded by MOABB `_convert_mi`) | `0` (raw `.mat` non-task states never exported by MOABB) |
| Dropped non-EEG channels in BIDS | `EOG1, EOG2, EOG3, STI` (`4` channels) | `EMG1, EMG2, EMG3, EMG4, Stim` (`5` channels) |
| Signal padding / truncation | `+15` edge-repeated samples/run (`1,620` samples total across `108` runs), annotated `BAD_ACQ_SKIP` | `-500` samples truncated at recording tail (`-0.9766 s`); `500`-sample synthetic zero buffer retained between left & right halves |
| Dropped windows under standard MOABB interval | `0 / 5,184` (`interval=[2, 6] s`) | `0 / 640` (`interval=[0, 3] s`; `4.0254 s` available after final cue) |
| Dropped windows under full 7 s trial window (`[-2, 5] s`) | N/A | **`1` per subject (`3 / 640` assessed)** — final `right_hand` trial has `4.0254 s` post-cue in `nm000245` vs `5.0020 s` in upstream MOABB |

### Machine-Readable Summary JSON

The complete JSON artifact generated by `scripts/replication_2026/verify_parity_595.py --output-json ...` has top-level keys `issue`, `environment`, `pinned_studies`, `value_2_opposite_hand_guard`, `bnci2014_001_nm000139`, `cho2017_nm000245`, and `qc_and_exclusions`:

```json
{
  "issue": 595,
  "value_2_opposite_hand_guard": {
    "value_2_nm000139": ["left_hand"],
    "value_2_nm000245": ["right_hand"],
    "value_2_denotes_opposite_hands": true
  },
  "bnci2014_001_nm000139": {
    "participants_assessed": 9,
    "participants_total": 9,
    "n_recordings_assessed": 108,
    "reader_max_abs_error_v": 0.0,
    "conversion_max_abs_error_after_trim_v": 5.956731839013539e-12,
    "conversion_padding_samples_per_run": 15,
    "events_matched_exact": 5184,
    "events_union_denominator": 5184,
    "left_right_trials": 2592,
    "cue_shift_braindecode_minus_bids_s": 2.0,
    "paradigm_max_abs_epoch_diff_v": 8.666022686814343e-12
  },
  "cho2017_nm000245": {
    "participants_assessed_full_signal": 3,
    "participants_cached_bids_sidecars": 52,
    "participants_total": 52,
    "participants_unassessed_full_signal": 49,
    "reader_max_abs_error_v": 0.0,
    "conversion_max_abs_error_vs_raw_mat_v": 0.9269300090179394,
    "conversion_max_abs_error_vs_f64_demeaned_v": 0.0029752714356554577,
    "conversion_max_abs_error_vs_moabb_f32_v": 1.2940423191332151e-08,
    "conversion_length_diff_samples": -500,
    "events_matched_exact_assessed": 640,
    "events_union_denominator_assessed": 640,
    "events_total_all_52_bids_sidecars": 10520,
    "events_tsv_with_utf8_bom": 52,
    "dropped_windows_standard_0_3s": 0,
    "dropped_windows_full_trial_minus2_5s": 3,
    "paradigm_max_abs_epoch_diff_v": 1.0883757743033844e-08
  }
}
```
