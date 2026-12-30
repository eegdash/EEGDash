# Issue #600 — CPU Parity Example, Work-Saved Benchmark, and EEGauge-Style Provenance (BCI IV-2a)

This document records the measured comparison of repeating a published four-class motor imagery analysis (**BCI Competition IV Dataset 2a / BNCI 2014-001**, subject 1, sessions `0train` and `1test`, 288 + 288 = 576 trials) on CPU using:

1. **EEGDash** (`nm000139` on NEMAR, BIDS `.bdf` + `events.tsv` + `electrodes.tsv`) via `EEGDashDataset`.
2. **MOABB upstream** (`BNCI2014_001` with `MOABB_DOWNLOAD_PROVIDER=upstream`, fetching `A01T.mat` and `A01E.mat` directly from `https://lampx.tugraz.at/~bci/database/001-2014/`).

Both routes feed the exact same 8–30 Hz zero-phase FIR bandpass filter, `[2.0, 6.0]` s post-cue epoch window (`(576, 22, 1001)` in volts), and CPU `CSP(n_components=8) + StandardScaler + LogisticRegression(max_iter=1000, random_state=42)` pipeline trained strictly on `0train` and evaluated on held-out `1test`.

---

## 1. Exact Reproduction Commands

All commands use the CPU environment and keep the repository tree clean.

### Runnable Sphinx-Gallery CPU Tutorial

```bash
MPLBACKEND=Agg \
PYTHONPATH="$PWD" \
EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash \
MNE_DATA=/home/molin/eegdash_swarm_cache/mne_data \
/home/molin/.venv-eegdash-swarm/bin/python \
  examples/tutorials/50_evaluation/plot_56_replication_cpu_parity.py
```

Measured warm-cache end-to-end runtime: **15 s** on CPU (EEGDash offline reuse `download=False`: `1.54 s` staging; MOABB: `1.39 s` staging; CSP+LR fit & eval: `1.04 s` per route).

### 3-Cold + 3-Warm Alternating Work-Saved Benchmark & Provenance Export

```bash
PYTHONPATH="$PWD" \
EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash \
MNE_DATA=/home/molin/eegdash_swarm_cache/mne_data \
/home/molin/.venv-eegdash-swarm/bin/python \
  scripts/replication_2026/bench_600_work_saved.py \
  --subject 1 \
  --n-cold 3 \
  --n-warm 3 \
  --cache-dir /home/molin/eegdash_swarm_cache/eegdash \
  --mne-data /home/molin/eegdash_swarm_cache/mne_data \
  --output-json /tmp/issue_600_benchmark.json \
  --provenance-json /tmp/issue_600_provenance.json
```

### Offline Unit Tests

```bash
PYTHONPATH="$PWD" /home/molin/.venv-eegdash-swarm/bin/pytest \
  tests/unit_tests/test_replication_600_work_saved.py -v
```

---

## 2. Environment & Hardware

| Field | Value |
| --- | --- |
| Timestamp (UTC) | `2026-12-30T06:36:48+00:00` |
| CPU | AMD Ryzen 7 9800X3D 8-Core Processor (16 logical cores, CPU-only) |
| RAM | 30.5 GiB |
| OS | Linux-7.0.0-44-generic-x86_64-with-glibc2.39 |
| Python | 3.12.3 |
| Key packages | `eegdash==0.9.1`, `mne==1.14.0.dev300+gb013b6495`, `mne-bids==0.22.0.dev3+g0240ab388`, `moabb==1.7.2`, `braindecode==2.1.0`, `scikit-learn==1.10.0`, `numpy==2.5.5`, `scipy==1.18.1` |

---

## 3. Work-Saved & Alternating Timing Benchmark (3 Cold + 3 Warm Trials)

To eliminate ordering and network-drift bias, trials alternate route order:

- Trial 1: `moabb_upstream` -> `eegdash`
- Trial 2: `eegdash` -> `moabb_upstream`
- Trial 3: `moabb_upstream` -> `eegdash`

Each cold trial runs in a fresh isolated temporary directory (`/tmp/issue600_cold_bench_<trial>`) and deletes it immediately in a `finally:` block so the shared cache is never modified.

### 3.1 Cold-Cache Stage Timings (Mean ± Std across 3 Alternating Trials)

| Stage / Metric | EEGDash (`nm000139`) | MOABB Upstream (`BNCI2014_001`) | Delta / Notes |
| --- | --- | --- | --- |
| Discovery (s) | `0.232 ± 0.016` (0.214–0.245) | `0.0001 ± 0.0001` (0.00003–0.00015) | Live BIDS catalog query vs hardcoded Python class |
| Download (s) | `17.866 ± 13.609` (9.392–33.564) | `18.227 ± 17.570` (7.157–38.485) | Comparable under transient WAN jitter |
| Preparation (s) | `4.581 ± 0.914` (3.875–5.613) | `2.489 ± 1.567` (1.462–4.292) | 12 BDF + BIDS sidecars vs 2 `.mat` files |
| Evaluation (s) | `2.763 ± 1.591` (1.555–4.565) | `1.340 ± 0.658` (0.632–1.934) | Identical CPU CSP+LR code (shared-host CPU variance) |
| **Total cold wall time (s)** | `25.440 ± 14.172` (15.036–41.581) | `22.055 ± 18.502` (10.803–43.410) | Within 1 std across network runs |
| Bytes downloaded | `76,951,616 B` (`73.39 MiB`) | `86,578,599 B` (`82.57 MiB`) | **−9.18 MiB (−11.12%)** via EEGDash |
| Bytes read on disk (EEG files) | `76,866,912 B` (`73.31 MiB`) | `86,578,599 B` (`82.57 MiB`) | 12 BDFs vs 2 monolithic `.mat` files |
| Unshimmed failures (MNE 1.14) | **0** | **1 / 1 probed** | `ValueError` on removed `standard_1005` montage |
| Failures after caller shim | 0 | 0 | 100% completion once shim applied |
| Effective trial coverage | `576 / 576` (`100.0%`) | `576 / 576` (`100.0%`) | Matched default protocol |

### 3.2 Warm-Cache Stage Timings (Mean ± Std across 3 Alternating Trials)

| Stage / Metric | EEGDash (`nm000139`) | MOABB Upstream (`BNCI2014_001`) | Delta / Notes |
| --- | --- | --- | --- |
| Discovery (s) | `0.245 ± 0.016` (0.229–0.261) | `0.00004 ± 0.000003` | Live query; `download=False` skips network completely |
| Download / Cache Check (s) | `0.105 ± 0.122` (0.013–0.243) | `0.142 ± 0.049` (0.087–0.178) | Warm no-op (948 B / 63,488 B metadata on trial 1; 0 B on trials 2–3) |
| Preparation (s) | `1.592 ± 1.100` (0.775–2.843) | `1.893 ± 0.598` (1.281–2.477) | EEGDash slightly faster warm BDF load |
| Evaluation (s) | `2.794 ± 1.243` (1.573–4.058) | `2.957 ± 1.522` (1.293–4.277) | Identical CPU CSP+LR scorer |
| **Total warm wall time (s)** | `4.736 ± 2.233` (2.852–7.202) | `4.993 ± 1.948` (2.752–6.284) | Comparable warm wall time (~4.7–5.0 s) |
| Bytes read on disk | `76,866,912 B` (`73.31 MiB`) | `86,578,599 B` (`82.57 MiB`) | **−11.12%** disk footprint |
| Failures (with shim) | 0 | 0 | Both 100% deterministic |

### 3.3 Engineering Effort, Glue Code, and Setup Steps Saved

Measured programmatically via `count_python_sloc()` (using AST docstring exclusion + token counting) on symmetrically formatted, minimal raw-level MNE epoching snippets (required for exact zero-phase FIR and volt-level parity across routes). The temporary MNE >= 1.14-dev montage compatibility shim (`standard_1005 -> fsaverage_1005`) is broken out separately from baseline MOABB upstream code, and MOABB's higher-level `MotorImagery` paradigm API is noted as a reference point:

| Work-Saved Dimension | EEGDash (`nm000139`) | MOABB Upstream (no shim) | MOABB Upstream (with MNE 1.14-dev shim) | Delta / Notes |
| --- | --- | --- | --- | --- |
| Raw-level MNE parity glue code (SLOC) | **33** | **32** | **39** (`32 + 7` shim) | `+1` SLOC vs no-shim (`-3.12%`); **−6 SLOC (−15.38%)** with shim |
| High-level paradigm reference (SLOC) | N/A (BIDS raw API) | **8** (`MotorImagery`) | **15** (`8 + 7` shim) | Uses MOABB default filtering rather than matched raw-level MNE FIR |
| Manual user setup steps | **3** | **4** | **5** (`4 + 1` shim) | **−1 step (−25.0%)** no-shim; **−2 steps (−40.0%)** with shim |
| Download integrity check | Automatic git-annex SHA-256 + size | None (unverified HTTPS + unpinned `pooch`) | None | Built-in integrity verification |
| Selective session/run download | Yes (`6.41 MB` per run) | No (`~43 MB` monolithic `.mat` per session) | No | Granular BIDS catalog queries |
| MNE >= 1.14-dev compatibility | Works out of the box | Fails unshimmed (`standard_1005` removed) | Works with caller shim | Zero compatibility shims needed in EEGDash |

**Apples-to-apples user setup steps** (excluding internal `.mat` / `.bdf` parser steps inside `get_data()` or `EEGDashRaw.raw` on both sides):

- **EEGDash (3 steps):**
  1. Configure `cache_dir` (or `EEGDASH_CACHE_DIR`) and query `EEGDashDataset(dataset="nm000139", subject="1")`.
  2. Stage integrity-verified BIDS `.bdf` + sidecars via `download_all()` (or reload offline with `download=False`).
  3. Filter 8–30 Hz and epoch `[2.0, 6.0]` s directly from BIDS EEG `Raw` annotations.
- **MOABB upstream (4 baseline steps, +1 temporary MNE 1.14-dev shim step = 5 total):**
  1. Configure `MNE_DATA` and pin `MOABB_DOWNLOAD_PROVIDER=upstream` for upstream BNCI URLs.
  2. Fetch and load subject 1 via `BNCI2014_001().get_data(subjects=[1])` (unverified HTTPS, no pinned SHA-256).
  3. Extract `stim`-channel events before dropping 3 EOG + 1 `stim` non-EEG channels.
  4. Filter 8–30 Hz and epoch `[2.0, 6.0]` s across the nested session/run dictionary.
  5. *(Temporary MNE >= 1.14-dev workaround)* Patch `moabb.datasets.bnci.base.make_standard_montage` (`standard_1005 -> fsaverage_1005`) around `get_data()`.

---

## 4. Paired Discrepancy Table & Matched vs Excluded Participant Scores

### 4.1 Paired Input Verification (`sub-1`, 12 runs, 576 trials)

| Check | EEGDash (`nm000139`) | MOABB Upstream (`BNCI2014_001`) | Status / Detail |
| --- | --- | --- | --- |
| Channels in loaded `Raw` | `22 EEG` | `26 total (22 EEG + 3 EOG + 1 stim)` | `matched_after_eeg_pick`: 22 EEG channels identical in name and order |
| Samples per run (250 Hz) | `96,750` | `96,735` | `bdf_record_padding`: +15 trailing samples (0.060 s) marked `BAD_ACQ_SKIP` at `386.94 s`; 0 trials affected |
| Matched-signal parity | `min r = 1.00000000` (`0.9999999999999573`) | reference | `exact_within_bdf_quantization`: max `|diff| = 5.96 pV`, mean RMS `= 2.52 pV` |
| Filtered `[2.0, 6.0]` s epochs | `(576, 22, 1001)` | `(576, 22, 1001)` | Max `|X_ed - X_mb| = 9.24 pV` |
| Labelled trials (`0train` + `1test`) | `576 / 576` (288 + 288) | `576 / 576` (288 + 288) | `exact_match`: max onset shift = `0` samples, `100%` label agreement |
| Legacy `.mat` artifact flags | Absent from BIDS `events.tsv` | `15 train + 7 test = 22 flagged` (ignored by default) | `metadata_asymmetry`: 100.0% matched under MOABB default; 96.18% (`554/576`) if rejected |
| MNE >= 1.14 compatibility | Works directly (`electrodes.tsv`) | Fails unshimmed (`standard_1005` removed) | `upstream_shim_required` on MNE `1.14.0.dev300` + MOABB `1.7.2` |

### 4.2 Participant-Level Score Differences: Matched Set Beside Excluded Cases

| Subset / Protocol | Train / Test Trials | Coverage | EEGDash | MOABB Upstream | Delta / Agreement |
| --- | --- | --- | --- | --- | --- |
| **Matched default set** (`0train -> 1test`) | `288 / 288` | `100.00%` (`576/576`) | Acc `0.684028` / Bal `0.684028` / Kappa `0.578704` | Acc `0.684028` / Bal `0.684028` / Kappa `0.578704` | `Δ = 0.000000`, **288/288 (100.0%) identical predictions** |
| Matched model on non-artifact `1test` trials | `288 / 281` | — | Acc `0.686833` (`193/281`) | Acc `0.686833` (`193/281`) | `Δ = 0.000000` |
| Matched model on artifact-flagged `1test` trials | `288 / 7` | — | Acc `0.571429` (`4/7`) | Acc `0.571429` (`4/7`) | `-0.1154` below non-artifact test trials |
| Artifact-rejected retrain (`artifact_handling="reject"`) on clean `1test` | `273 / 281` | `96.18%` (`554/576`) | N/A (flags not in BIDS) | Acc `0.697509` (`196/281`) | `+0.0107` vs matched model on clean test (flagged test stays `0.571429`) |
| BDF padding excluded samples (`BAD_ACQ_SKIP`) | `0` trials excluded | `180` trailing samples (`0.0155%`) | No effect on trials | Not present | `0` trials lost |

---

## 5. Sample EEGauge-Style Provenance JSON Excerpt

Generated directly by `scripts/replication_2026/bench_600_work_saved.py --provenance-json ...` following the `YG-paaleee/eegauge` `bci-evaluation-card/0.1` schema with exact record/split IDs, input SHA-256 hashes, pretraining overlap policy (`"none"` for from-scratch CPU baselines; `"unknown"` for opaque pretrained models), software/hardware metadata, seeds, timing/cost, and credits:

```json
{
  "schema": "bci-evaluation-card/0.1",
  "backend": "eegdash",
  "dataset_id": "nm000139",
  "source": "nemar",
  "retrieved_at": "2026-12-30T06:36:48+00:00",
  "record_query": { "dataset": "nm000139", "subject": "1" },
  "selected": {
    "n_records": 12,
    "n_sessions": 2,
    "n_subjects": 1,
    "subjects": ["1"],
    "record_ids": [
      "nm000139/sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_eeg.bdf",
      "... (12 total BDF records across 0train and 1test)"
    ],
    "split_ids": {
      "train": ["sub-1_ses-0train_run-0", "sub-1_ses-0train_run-1", "sub-1_ses-0train_run-2", "sub-1_ses-0train_run-3", "sub-1_ses-0train_run-4", "sub-1_ses-0train_run-5"],
      "test": ["sub-1_ses-1test_run-0", "sub-1_ses-1test_run-1", "sub-1_ses-1test_run-2", "sub-1_ses-1test_run-3", "sub-1_ses-1test_run-4", "sub-1_ses-1test_run-5"]
    }
  },
  "input_files": {
    "eegdash_nm000139": [
      {
        "path": "nm000139/sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_eeg.bdf",
        "bytes": 6405576,
        "sha256": "eaf100254fce1f73832e40a92d4e87fd177bf68a69a736c87dbb384d6a0b66ee"
      }
    ],
    "moabb_bnci2014_001": [
      {
        "path": "MNE-bnci-data/~bci/database/001-2014/A01T.mat",
        "bytes": 42806453,
        "sha256": "054f02e70cf9c4ada1517e9b9864f45407939c1062c6793516585c6f511d0325"
      },
      {
        "path": "MNE-bnci-data/~bci/database/001-2014/A01E.mat",
        "bytes": 43772146,
        "sha256": "53d415f39c3d7b0c88b894d7b08d99bcdfe855ede63831d3691af1a45607fb62"
      }
    ]
  },
  "pretraining_overlap": {
    "evaluated_baseline": {
      "model_type": "from_scratch",
      "status": "none",
      "overlapping_datasets": []
    },
    "opaque_foundation_model_policy": {
      "model_type": "pretrained",
      "status": "unknown",
      "overlapping_datasets": []
    }
  },
  "random_seeds": {
    "sklearn_logistic_regression_random_state": 42,
    "csp_solver": "deterministic_eigenvalue"
  },
  "compute": {
    "n_cold_trials_per_route": 3,
    "n_warm_trials_per_route": 3,
    "estimated_cost_usd": 0.0,
    "cost_basis": "local CPU workstation (no cloud GPU)"
  },
  "evaluation": {
    "matched_set": {
      "eegdash_accuracy": 0.684028,
      "moabb_upstream_accuracy": 0.684028,
      "accuracy_delta": 0.0,
      "prediction_agreement": 1.0
    }
  }
}
```

---

## 6. Clean-Room Rerun Instructions

To rerun everything from scratch without touching existing user caches:

```bash
CLEAN_ROOT=$(mktemp -d /tmp/issue600_cleanroom_XXXXXX)
export EEGDASH_CACHE_DIR="$CLEAN_ROOT/eegdash"
export MNE_DATA="$CLEAN_ROOT/mne_data"
export MOABB_DOWNLOAD_PROVIDER=upstream
export MPLBACKEND=Agg
export PYTHONPATH="$PWD"

# 1. Stage subject 1 and verify paired parity + figure generation
/home/molin/.venv-eegdash-swarm/bin/python \
  examples/tutorials/50_evaluation/plot_56_replication_cpu_parity.py

# 2. Run 3 cold (isolated /tmp) + 3 warm alternating trials and export provenance
/home/molin/.venv-eegdash-swarm/bin/python \
  scripts/replication_2026/bench_600_work_saved.py \
  --subject 1 --n-cold 3 --n-warm 3 \
  --cache-dir "$EEGDASH_CACHE_DIR" --mne-data "$MNE_DATA" \
  --output-json "$CLEAN_ROOT/benchmark.json" \
  --provenance-json "$CLEAN_ROOT/provenance.json"

# 3. Run offline unit tests
/home/molin/.venv-eegdash-swarm/bin/pytest \
  tests/unit_tests/test_replication_600_work_saved.py -v

# 4. Clean up temporary directories
rm -rf "$CLEAN_ROOT"
```

---

## 7. Tool & Dataset Credits

- **Dataset**: BCI Competition IV Dataset 2a (`BNCI2014_001` / NEMAR `nm000139`, DOI `10.82901/nemar.nm000139`, License `CC-BY-ND-4.0`). Original publication: Tangermann et al. (2012), *Review of the BCI Competition IV*, Frontiers in Neuroscience, 6, 55 (`doi:10.3389/fnins.2012.00055`).
- **Tools**: EEGDash, MNE-Python, MNE-BIDS, MOABB, Braindecode, scikit-learn, NumPy, SciPy, and EEGauge (`YG-paaleee/eegauge`, `bci-evaluation-card/0.1` provenance convention).
