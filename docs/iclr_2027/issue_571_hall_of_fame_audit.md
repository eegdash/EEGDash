# ICLR 2027 Hall of Fame Readiness & Integration Audit (`eegdash/EEGDash#571`)

- **Tracker Issue:** `eegdash/EEGDash#571`
- **Verified At (UTC):** `2026-12-30T06:51:08Z`
- **EEGDash Live Catalog:** `1634` datasets (`cached-live-snapshot`, `961` NEMAR `nm*`), package CSV fallback: `740` rows
- **Stage-1 Ingestion Fetchers Present:** `datarn.py, eegmanylabs.py, fetch_neurips2025.py, figshare.py, local_bids.py, nemar.py, openneuro.py, osf.py, scidb.py, zenodo.py`

## Executive Summary

| Issue | Paper | Category | Readiness | Score | License | Public Assets Verified |
| --- | --- | --- | --- | ---: | --- | --- |
| #563 | **IESSEEG** | `open_eeg_dataset` | `needs_fetcher_adapter` | 75 | `CC-BY-4.0` | 2 HF BIDS repos (2739 & 2873 files) + 3 MIT GitHub repos |
| #564 | **STRUM** | `open_eeg_dataset` | `ready_for_ingestion` | 80 | `CC-BY-SA-4.0` | NEMAR nm000284 v1.0.1 (1166 BDFs, 512 GB) |
| #565 | **EntiNeuro** | `open_eeg_dataset` | `blocked_awaiting_release` | 10 | `Unknown` | OpenReview accepted; no public repo/data drop yet |
| #566 | **PhysioTRACE** | `auditing_evaluation_benchmark` | `protocol_interop_ready` | 95 | `MIT` | GitHub MIT (`v0.1.3`), arXiv:2609.34466v2, 3/3 EEG datasets in catalog |
| #567 | **Promises and Perils of EEG-FMs** | `auditing_evaluation_benchmark` | `blocked_awaiting_release` | 15 | `Unknown` | OpenReview accepted; no public repo/data drop yet |
| #568 | **Beyond Accuracy** | `auditing_evaluation_benchmark` | `protocol_interop_ready` | 95 | `MIT` | GitHub MIT, arXiv:2605.17562v3, 8/8 benchmarks in catalog |
| #569 | **ShortEEG-Bench** | `auditing_evaluation_benchmark` | `blocked_awaiting_release` | 15 | `Unknown` | OpenReview accepted; no public repo/data drop yet |
| #570 | **Neurodata Without Boredom** | `auditing_evaluation_benchmark` | `protocol_interop_ready` | 95 | `MIT` | GitHub MIT (`v2`, 8 mouse tasks), arXiv:2605.12808v3 |

### Readiness Distribution

- `blocked_awaiting_release`: **3**
- `needs_fetcher_adapter`: **1**
- `protocol_interop_ready`: **3**
- `ready_for_ingestion`: **1**

---

## 1. `#564` STRUM (`nm000284`) — Live NEMAR & EEGDash Probe

- **OpenReview:** https://openreview.net/forum?id=0eLmEWkKWY
- **NEMAR Endpoint:** `https://data.nemar.org/nm000284/metadata.json` (snapshot `v1.0.1`, published `2026-09-28 19:43:14`)
- **License:** `CC-BY-SA-4.0` (anonymous review metadata: `anonymous=True`, `dataset_doi=None`)
- **Scale on NEMAR:** `66` subjects, `33` sessions, `14922` files (`512 GB` / `550239019072` bytes), `1166` BDF records in `v1.0.1/records.json` (`{'eeg': 590, 'emg': 576}`, total duration `337.17` h)
- **Sampling Frequencies (`records.json`):** `{'2048.0': 6, '512.0': 1160}`
- **Channel Counts by Datatype:** `{'eeg:238': 501, 'eeg:270': 75, 'eeg:281': 14, 'emg:43': 576}`
- **Modalities / Tasks:** modalities=`['BEH', 'EEG', 'EMG', 'MOTION']`, tasks=`['blockA', 'blockB', 'blockC', 'blockD', 'blockE', 'blockunknown', 'lull']`

### EEGDash Catalog & Backend Probe Results

- `dataset_summary.csv` hit: `False`
- Live `DatasetSnapshot` hit: `False`
- `EEGDash().find(dataset='nm000284')` count: `0`
- `EEGDashDataset(dataset='nm000284')`: `ValueError: No datasets found matching the query: {'dataset': 'nm000284'}`
- `NemarMetadataClient().get_dataset('nm000284')`: `NemarContractError: Unsupported NEMAR neuroschema version` (NEMAR serves neuroschema `0.6.2`; `eegdash/nemar_backend.py` currently only accepts `0.4.x`)
- `data.nemar.org/nm000284/latest/records.json` fast-path reachable: `True`

### Real End-to-End Signal Readability Probe (`nm000284`)

- **Probed Recording:** `sub-063/ses-31/eeg/sub-063_ses-31_task-lull_run-5_eeg.bdf` (`484466` bytes)
- **Loader Path:** `discover_local_bids_records` → `EEGDashDataset(records=recs, download=False)` → `ds.datasets[0].raw`
- **Status:** `ok=True`, reader=`RawBDF`
- **Signal Shape & Rate:** shape=`[270, 512]`, dtype=`float64`, sfreq=`512.0` Hz, duration=`1.0` s, all_finite=`True`
- **Channel Types:** `{'ecg': 2, 'eeg': 207, 'eog': 2, 'gsr': 2, 'misc': 56, 'stim': 1}`
- **BIDS Metadata:** annotations=`2`, local_bids_record_sfreq=`None`, sidecar_sfreq=`512.0`, manufacturer=`BioSemi`

### STRUM Ingestion Gaps & Recommended Actions

- **Gap:** nm000284 is absent from eegdash/dataset/dataset_summary.csv
- **Gap:** nm000284 is absent from live EEGDash DatasetSnapshot catalog
- **Gap:** EEGDash().find(dataset='nm000284') returns 0 records
- **Gap:** eegdash.nemar_backend.NemarMetadataClient rejects neuroschema v0.6.2 (regex only permits 0.4.x)
- **Gap:** Upstream NEMAR metadata still has anonymous=true, authors=[], and dataset_doi=null from double-blind review
- **Gap:** NEMAR metadata.json reports recordings_unavailable=1094 of 1166, even though v1.0.1/records.json lists all 1166 BDF records with durations
- **Action:** Run stages 1-5 ingestion pipeline and inject into EEGDash DB
- **Action:** Verify BIDS 1.10.0 sidecar and record extraction

---

## 2. `#563` IESSEEG — HuggingFace BIDS & MIT Repository Audit

- **OpenReview:** https://openreview.net/forum?id=hphaxV0AGr

### HuggingFace Dataset Releases

| HF Dataset | Revision SHA | Gated | Files | EDFs | Subjects | BIDS | License | Duration (h) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `roychowdhuryresearch/IESSEEG` | `394aec131a1e` | `False` | 2739 | 600 | 100 | `1.9.0` | `CC-BY-4.0` | 266.9 (paper v1.0) |
| `Capur/IESSEEG` | `1c32ee3a425a` | `False` | 2873 | 950 | 100 | `1.9.0` | `CC-BY-4.0` | 3172.47 orig / 3523.06 total |

### IESSEEG BIDS Details & Ingestion Readiness

- **`roychowdhuryresearch/IESSEEG`**: sessions=`['ses-01']`, tasks=`['task-awake', 'task-sleep', 'task-unknown']`, sample_sfreq=`200.0` Hz, sample_chans=`41`, utf8_bom_tsv=`True`, downloads=`302`
  - Note: TSV files include UTF-8 BOM (\ufeff); stage-3 BIDS digest should open TSV sidecars with encoding='utf-8-sig'
  - Note: dataset_description.json has placeholder/missing DatasetDOI
- **`Capur/IESSEEG`**: sessions=`['ses-control', 'ses-post', 'ses-pre']`, tasks=`['task-awake', 'task-rest', 'task-sleep']`, sample_sfreq=`200.0` Hz, sample_chans=`21`, utf8_bom_tsv=`False`, downloads=`5872`
  - Subsets: `{'clinician_selected': 600, 'original_long': 150, 'simulated_routine': 200}`, visits: `{'CONTROL': 350, 'POST': 250, 'PRE': 350}`
  - BIDS validator: `bids-validator 3.0.2` (`errors=0`, `warnings=14854`)
  - Note: dataset_description.json has placeholder/missing DatasetDOI

### IESSEEG Companion GitHub Repositories

| Repository | HEAD SHA | Tags | License | Key Dependencies |
| --- | --- | --- | --- | --- |
| [`IESSEEG/IESSEEG`](https://github.com/IESSEEG/IESSEEG) | `eb521df0fad2` | `—` | `MIT` | numpy>=1.26, pandas>=2, scipy>=1.11, scikit-learn>=1.4, joblib, PyYAML |
| [`roychowdhuryresearch/IESSEEG-benchmark`](https://github.com/roychowdhuryresearch/IESSEEG-benchmark) | `2c3791d27f14` | `—` | `MIT` | torch==2.7.1, torchvision==0.22.0, torchaudio==2.7.1, lightning==2.4.0, timm==1.0.15, einops>=0.8, opt_einsum==3.4.0, linear_attention_transformer |
| [`roychowdhuryresearch/IESSEEG-toolbox`](https://github.com/roychowdhuryresearch/IESSEEG-toolbox) | `ada1dbff681c` | `—` | `MIT` | — |

---

## 3. Ready Protocol & Interop Benchmarks (`#566`, `#568`, `#570`)

### `#566` PhysioTRACE — PhysioTRACE: Provenance-Aware Stress Tests for Physiological Foundation Models

- **OpenReview:** https://openreview.net/forum?id=KJQOfdoqqI
- **arXiv:** `2609.34466v2`
- **Readiness:** `protocol_interop_ready` (score `95`)

| Repository | HEAD SHA | Tags | License | Key Dependencies |
| --- | --- | --- | --- | --- |
| [`AyanaMussabayeva/physiotrace`](https://github.com/AyanaMussabayeva/physiotrace) | `cca091dcb7a6` | `paper-assets-1, v0.1.0, v0.1.0a1, v0.1.1, v0.1.2, v0.1.3` | `MIT` | numpy>=1.24, scipy>=1.10, scikit-learn>=1.3, pandas>=2.0 |

**EEGDash Catalog Overlap (3/4 datasets matched):**

| Benchmark / Dataset | Matched | EEGDash Dataset ID(s) | Subjects | Records |
| --- | --- | --- | --- | --- |
| PhysioNet EEGMMIDB (motor_data.py) | `True` | `on004362` | 109 | 1526 |
| HMC Sleep Staging 1.1 (hmc_data.py) | `True` | `nm001123` | 151 | 151 |
| NMT Scalp EEG (nmt_data.py) | `True` | `nm000181` | 2417 | 2417 |
| PTB-XL ECG (ptbxl_*) | `False` | — | — | — |

**Concrete EEGDash Integration Interfaces:**

- eegdash.dataset.EEGDashDataset (description provenance + subject clusters)
- eegdash.dataset.snapshot.DatasetSnapshot (cross-dataset source/montage metadata)
- physiotrace.audit_observational / audit_paired on frozen encoder embeddings

### `#568` Beyond Accuracy — Beyond Accuracy: Robustness, Interpretability and Expressiveness of EEG Foundation Models

- **OpenReview:** https://openreview.net/forum?id=HGxmIPIXBk
- **arXiv:** `2605.17562v3`
- **Readiness:** `protocol_interop_ready` (score `95`)

| Repository | HEAD SHA | Tags | License | Key Dependencies |
| --- | --- | --- | --- | --- |
| [`urbansirca/Beyond-Accuracy-Robustness-Interpretability-and-Expressiveness-of-EEG-Foundation-Models`](https://github.com/urbansirca/Beyond-Accuracy-Robustness-Interpretability-and-Expressiveness-of-EEG-Foundation-Models) | `47afb033608b` | `—` | `MIT` | python=3.11.8, braindecode==0.8.1, clearml==1.16.1, einops==0.8.1, h5py==3.8.0, linear_attention_transformer==0.19.1, numpy, pandas==1.5.3 |

**EEGDash Catalog Overlap (8/8 datasets matched):**

| Benchmark / Dataset | Matched | EEGDash Dataset ID(s) | Subjects | Records |
| --- | --- | --- | --- | --- |
| Physionet Eyes | `True` | `on004362` | 109 | 1526 |
| Physionet MI | `True` | `on004362` | 109 | 1526 |
| Physionet ME | `True` | `on004362` | 109 | 1526 |
| KU MI | `True` | `nm000338` | 54 | 216 |
| KU ERP | `True` | `nm000323` | 54 | 216 |
| High Gamma | `True` | `nm000172` | 14 | 28 |
| Pavlov memory | `True` | `on003838` | 65 | 130 |
| Sleep EDF | `True` | `nm000185` | 100 | 197 |

**Concrete EEGDash Integration Interfaces:**

- eegdash.dataset.EEGDashDataset (8/8 benchmarks already in live catalog)
- eegdash.dataset.channel_positions (true channel drop vs zero-padding)
- braindecode + EEGDash token-level / block-wise probing pipelines

### `#570` Neurodata Without Boredom — Neurodata Without Boredom: Benchmarking Agentic AI for Data Reuse

- **OpenReview:** https://openreview.net/forum?id=nMfoOlJcm6
- **arXiv:** `2605.12808v3`
- **Readiness:** `protocol_interop_ready` (score `95`)

| Repository | HEAD SHA | Tags | License | Key Dependencies |
| --- | --- | --- | --- | --- |
| [`kristinbranson/data-format`](https://github.com/kristinbranson/data-format) | `86484ca83332` | `v2` | `MIT` | python=3.13, torch==2.9.1+cu128, torchvision==0.24.1+cu128, numpy==2.3.5, scipy==1.17.1, matplotlib==3.10.9, tqdm==4.67.3, opencv-python==4.13.0.92 |

**Concrete EEGDash Integration Interfaces:**

- eegdash.io.nwb (read_raw_nwb + timestamp jitter tolerance)
- eegdash.to_bids.core + eegdash.to_bids.adapter.Adapter (plan/scan/write/finish)
- scripts/ingestions/4_validate_output.py (process-rubric & verifier checks)

---

## 4. Awaiting Public Release (`#565`, `#567`, `#569`)

| Issue | Paper | OpenReview | arXiv Search | HF Dataset Search | Blockers |
| --- | --- | --- | --- | --- | --- |
| #565 | **EntiNeuro** | [forum](https://openreview.net/forum?id=BBbDsl4JxS) | `0 hits` | `0 hits` | No public EEG dataset archive verified |
| #567 | **Promises and Perils of EEG-FMs** | [forum](https://openreview.net/forum?id=1BgLPiFs5i) | `0 hits` | `0 hits` | No public official code or benchmark release verified |
| #569 | **ShortEEG-Bench** | [forum](https://openreview.net/forum?id=qd6JcY55hS) | `0 hits` | `0 hits` | No public official code or benchmark release verified |

---

## 5. Priority Action Plan for `eegdash/EEGDash#571`

1. **P0 — Unblock STRUM (`#564`, `nm000284`) ingestion:** Relax `eegdash/nemar_backend.py` neuroschema check from `0.4.x` to `0.[4-6].x` (matching live `data.nemar.org/nm000284/metadata.json` v0.6.2) and ingest `nm000284` via existing NEMAR stages 1-5 (`latest/records.json` already serves all 1,166 BDF records).
2. **P0 — Add HuggingFace stage-1 fetcher for IESSEEG (`#563`):** Implement `scripts/ingestions/1_fetch_sources/huggingface.py` targeting `Capur/IESSEEG` (ICLR 2027 v1.1, 3,172.47 h original long / 950 EDFs, BIDS 1.9.0, 0 validator errors, CC-BY-4.0) while preserving cross-reference to `roychowdhuryresearch/IESSEEG` (v1.0, 2,739 files, 600 EDFs, note UTF-8 BOM TSV handling).
3. **P1 — Wire PhysioTRACE (`#566`) & Beyond Accuracy (`#568`) onto live catalog:** All 3 PhysioTRACE EEG datasets (`on004362`, `nm001123`, `nm000181`) and all 8 Beyond Accuracy benchmarks (`on004362`, `nm000338`, `nm000323`, `nm000172`, `on003838`, `nm000185`) are already indexed in EEGDash; expose provenance-column extraction (`EEGDashDataset.description` / `DatasetSnapshot`) and true channel-drop evaluation hooks without zero-padding.
4. **P1 — Adopt Neurodata Without Boredom (`#570`) conversion rubrics:** Align `eegdash.to_bids.core` / `eegdash.io.nwb` regression checks and `scripts/ingestions/4_validate_output.py` against the MIT process-rubric and outcome-verifier pattern from `kristinbranson/data-format`.
5. **P2 — Watchlist (`#565` EntiNeuro, `#567` Promises & Perils, `#569` ShortEEG-Bench):** Re-run `scripts/iclr_2027/verify_571_hall_of_fame.py --write` once camera-ready code/data repositories are linked.
