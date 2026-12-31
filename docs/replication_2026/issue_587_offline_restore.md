# Issue #587: Offline Restore Verification Against Exact Catalog and File Set

Date: 2026-12-30  
Catalog lock revision: `20261230T002000Z-8895416528` (`created_at`: `2026-12-30T00:20:00.004438Z`, 1,634 datasets, 432,749 records, 2,130,318 files)  
Branch: `feat/issue-587-offline-restore-verify`

## 1. Executive Summary

We audited EEGDash's catalog parity across the 1,000-record pagination boundary and audited offline manifest hash coverage across keyless files, inherited BIDS sidecars, companion files, and directory recordings:

1. **Parquet vs Paginated REST Catalog Parity (>1,000 records):**
   - Verified 100% distinct `data_name` parity (zero missing, zero extra, identical canonical ID-set SHA-256) and exact `lock.json` `records_sha256` matches across three >1,000-record datasets (`ds003816`: 1,077 records; `ds005506` aliased via NEMAR twin to `on005506`: 1,405 records; `EEG2025r1`: 1,342 records).
   - **Important alias finding:** `ds005506` is not listed under `ds005506` in `lock.json` or `datasets.parquet`; `EEGDash().find(dataset="ds005506")` transparently resolves to its NEMAR twin `on005506` (1,405 records across two REST pages of 1,000 + 405), which matches `datasets/on005506/records.parquet` 100%.
2. **Audit of Keyless Files, Inherited Sidecars, Companions & Directory Recordings:**
   - Live `files.parquet` tables confirm that **most BIDS sidecars and many companions carry no upstream SHA-256 / git-annex key**:
     - `nm000139/files.parquet` (544 rows): 108/108 `data` rows have `sha256`, **0/432 `sidecar`** and **0/4 `root`** rows have `sha256`; furthermore, 36 session-level inherited position sidecars (`sub-*/ses-*/eeg/*_space-CapTrak_{electrodes.tsv,coordsystem.json}`) are omitted from both `dep_keys` and `files.parquet`.
     - `on005506/files.parquet` (7,050 rows): 1,405/2,810 `data` rows have `sha256` (1,405 companion data files are keyless), **0/4,215 `sidecar`** and **0/25 `root`** rows have `sha256`.
     - `ds003816/files.parquet` (6,430 rows) and `EEG2025r1/files.parquet` (5,368 rows): **0** rows carry an upstream `sha256`.
   - In `eegdash/corpus.py`, `_check()` only hashes entries where `entry["key"]` is truthy (`elif level == "hash" and entry["key"]:`), and `_expected_files()` does not walk inherited BIDS sidecars, EEGLAB `.fdt` companions, or nested directory-recording files (`.ds/*`, `.mefd/*`). Consequently, a same-size byte modification to a keyless sidecar, inherited sidecar, companion, or directory member passes `verify(level="hash")` undetected.
3. **Implementation (`eegdash/dataset/snapshot.py`):**
   - Preserved `DatasetSnapshot` 100% backward-compatibly for the docs build and CI health gate.
   - Added `OfflineRestoreSnapshot` (`plan()`, `from_manifest()`, `verify(level="hash"|"size")`, `status()`, `records()`, `verify_records()`), `RestoreVerificationReport`, `FileVerificationResult`, and `compare_catalog_parity` / `CatalogParityReport`.
   - Verification explicitly distinguishes five states:
     - `archive_verified`: verified against an authoritative upstream archive digest (git-annex key or `files.parquet` SHA-256).
     - `local_recorded`: keyless recording, sidecar, inherited sidecar, companion, or directory member verified against its locally recorded staging SHA-256.
     - `optional_absent`: optional sidecar recorded as absent at staging time and still absent at restore time.
     - `missing_required`: required recording, companion, directory member, or staged sidecar missing on disk.
     - `hash_mismatch` (surfaced via `report.corrupted`): size mismatch, digest mismatch (including same-size byte tampering), or unexpected file appearing where absent at staging time.

---

## 2. Live Catalog Parity Probe (Parquet vs Paginated REST, >1,000 Records)

### Endpoints & Lock Revision
- Catalog page: `https://data.eegdash.org/catalog`
- Lockfile: `https://data.eegdash.org/api/eegdash/catalog/lock.json`
- Per-dataset Parquet: `https://data.eegdash.org/api/eegdash/datasets/<dataset_id>/records.parquet`
- Paginated REST: `EEGDash().find(dataset=...)` (`EEGDashAPIClient._paged`, 1,000-record pages)

### Exact Command
```bash
PYTHONPATH="$PWD" /home/molin/.venv-eegdash-swarm/bin/python -c '
import hashlib, io, json, urllib.request, pandas as pd
from eegdash import EEGDash
from eegdash.dataset.snapshot import compare_catalog_parity

api = EEGDash()
lock = json.loads(urllib.request.urlopen("https://data.eegdash.org/api/eegdash/catalog/lock.json", timeout=20).read())
rev = lock["artifacts"]["records_all_parquet"]["relpath"].split("/", 1)[0]
for rest_ds, pq_ds in (("ds003816", "ds003816"), ("ds005506", "on005506"), ("EEG2025r1", "EEG2025r1")):
    pq_bytes = urllib.request.urlopen(f"https://data.eegdash.org/api/eegdash/datasets/{pq_ds}/records.parquet", timeout=30).read()
    rep = compare_catalog_parity(
        pd.read_parquet(io.BytesIO(pq_bytes)),
        api.find(dataset=rest_ds),
        id_field="data_name",
        query={"dataset": rest_ds, "served_as": pq_ds},
        catalog_revision=rev,
        parquet_sha256=hashlib.sha256(pq_bytes).hexdigest(),
        lock_sha256=lock["datasets"][pq_ds]["records_sha256"],
    )
    print(json.dumps(rep.to_dict(), indent=2))
'
```

### Observed Results (`catalog_revision = 20261230T002000Z-8895416528`)

| Query (`dataset`) | Served As | Parquet Distinct | REST Distinct | Only Parquet | Only REST | Canonical ID-Set SHA-256 (Parquet == REST) | `records.parquet` SHA-256 == `lock.json` |
|---|---|---:|---:|---:|---:|---|---|
| `ds003816` | `ds003816` | 1,077 | 1,077 | 0 | 0 | `9be960815c40fdf4cb77550a993a4044cba98f731ad31f055ef733d6f0c4f83d` | `a46433fa57f63141...2b718f` (match) |
| `ds005506` | `on005506` | 1,405 | 1,405 | 0 | 0 | `9072816670f1516e071c00ce1a85d8c51b86e2aa97907190ca956a0d17d4eda4` | `887807039db93209...1fa180` (match) |
| `EEG2025r1` | `EEG2025r1` | 1,342 | 1,342 | 0 | 0 | `ef8a7769936e55456a894b2f1db51fa4f6dbebbdcdb921df4ce7b158adb3fd64` | `8adb79757b18a810...cdf0f0` (match) |

Exclusions applied: `[]` (none). All three >1,000-record queries achieved `exact_match: true` and `checksum_match: true`.

---

## 3. Audit of Keyless Files & Sidecar Coverage in Live `files.parquet`

| Dataset | Total Rows | `data` (with / without `sha256`) | `sidecar` (with / without `sha256`) | `root` (with / without `sha256`) | Notes |
|---|---:|---|---|---|---|
| `nm000139` | 544 | 108 / 0 | 0 / 432 | 0 / 4 | 36 inherited `electrodes.tsv` & `coordsystem.json` files absent from `dep_keys` and `files.parquet` |
| `on005506` | 7,050 | 1,405 / 1,405 | 0 / 4,215 | 0 / 25 | Half of `data` files (companions) and 100% of sidecars/root are keyless |
| `ds003816` | 6,430 | 0 / 3,220 | 0 / 3,206 | 0 / 4 | 100% keyless in `files.parquet` |
| `EEG2025r1` | 5,368 | 0 / 1,342 | 0 / 4,026 | — | 100% keyless in `files.parquet` |

---

## 4. Real Cached Recording Offline Restore (`nm000139`, Network Blocked)

Source cache: `/home/molin/eegdash_swarm_cache/eegdash/nm000139` copied into an isolated temporary directory for query:
`{"dataset": "nm000139", "subject": "1", "session": "0train", "run": "0", "task": "imagery"}`
(`events.json` removed before staging to include a realistic `optional_absent` sidecar alongside staged files).

### 4.1 Clean Offline Restore (with `socket.create_connection`, `urllib.request.urlopen`, and `requests.Session.request` raising `RuntimeError`)

- **Recording ID:** `nm000139_sub-1_ses-0train_task-imagery_run-0_eeg.bdf`
- **Canonical ID-set SHA-256:** `aba56f16ee4324a3159747fc8ce86f6f7c559f7752d2bec9d150e9d5bec7d601`
- **Offline record parity (`verify_records`):** `exact_match = True` (1 == 1)
- **Verification counts (`verify(level="hash")`):**
  - `archive_verified`: **1** (`sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_eeg.bdf`, 6,405,576 B, archive SHA-256 `eaf100254fce1f73...`)
  - `local_recorded`: **9** (4 root files: `README.md`, `dataset_description.json`, `participants.json`, `participants.tsv`; 3 run sidecars: `channels.tsv`, `eeg.json`, `events.tsv`; 2 inherited session position sidecars: `sub-1_ses-0train_space-CapTrak_coordsystem.json`, `sub-1_ses-0train_space-CapTrak_electrodes.tsv`)
  - `optional_absent`: **1** (`sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_events.json`)
  - `missing_required`: **0**
  - `hash_mismatch`: **0**
- **Signal & Event Parity (reference vs network-blocked offline restore):**
  - Raw shape: `(22, 96750)` at `250.0 Hz`
  - Digitization points loaded from inherited position sidecars: `25`
  - Events: `48`, `event_id = {'feet': 1, 'left_hand': 2, 'right_hand': 3, 'tongue': 4}`
  - First 250-sample signal slice SHA-256:
    - Reference: `77abeb41e255d8ad3e603b3ce8355b40bad15e44cbe73f85e1bdc1bb4047d083`
    - Offline:   `77abeb41e255d8ad3e603b3ce8355b40bad15e44cbe73f85e1bdc1bb4047d083` (`slice_exact_match = True`)

### 4.2 Same-Size Byte Tamper Detection (Previously Uncovered Inherited Sidecar & Keyless Sidecar)

1. **Inherited `sub-1/ses-0train/eeg/sub-1_ses-0train_space-CapTrak_electrodes.tsv`** (replaced `b"Fz"` with `b"FX"`, preserving exact size `1658 B`):
   - `verify(level="size")`: `ok = True` (size-only check misses same-size edit)
   - `verify(level="hash")`: `ok = False`, `counts = {"archive_verified": 1, "local_recorded": 8, "optional_absent": 1, "missing_required": 0, "hash_mismatch": 1}`
   - Detail: `sha256 mismatch (local): expected 499ec5d5f73ba81d..., got fca32dd489feb8bc...` (`expected_size = actual_size = 1658`)

2. **Keyless `sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_events.tsv`** (replaced `b"left_hand"` with `b"left_hanX"`, preserving exact size `1357 B`):
   - `verify(level="hash")`: `ok = False`, `counts = {"archive_verified": 1, "local_recorded": 8, "optional_absent": 1, "missing_required": 0, "hash_mismatch": 1}`
   - Detail: `sha256 mismatch (local): expected 3d5dfadeafae018c..., got 784759a98e1326b5...` (`expected_size = actual_size = 1357`)

### 4.3 Missing Required File vs Optional Absent Sidecar

Deleted staged `sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_channels.tsv` while `events.json` remained absent:
- `verify(level="hash")`: `ok = False`, `counts = {"archive_verified": 1, "local_recorded": 8, "optional_absent": 1, "missing_required": 1, "hash_mismatch": 0}`
- `missing_required`: `sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_channels.tsv` (`required: true`, `expected_size: 1320`, `expected_digest: 82a2eca72084ad40...`)
- `optional_absent`: `sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_events.json` (`required: false`, `expected_size: null`, `digest_source: "none"`)
