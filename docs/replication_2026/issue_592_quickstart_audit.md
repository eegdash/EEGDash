# Issue #592 Audit: Lightweight Parquet Query, Tutorial Install Paths, and Copy-Button Hygiene

## Scope and Environment

- **Date (UTC):** 2026-12-30
- **Platform:** `Linux molinpc 7.0.0-44-generic #44~24.04.1-Ubuntu SMP x86_64`
- **Python / Installer:** Python `3.12.3`, `uv 0.14.0`
- **Repository package version:** `eegdash 0.9.1` (editable install from local worktree)
- **Catalog snapshot:** `20261230T002000Z-8895416528` (`created_at: 2026-12-30T00:20:00.004438Z`)
- **Dataset under test:** Nakanishi2015 SSVEP (`nm000118`, 9 recordings, `nm000118.parquet` = `11,654` bytes, SHA-256 `9652c12ba6a3955b2b335340585c3617a6acdf48828bca5116e6ddb7ccdbd93b`)

## 1. Clean-Environment Install Footprint and Timing

Each environment was created from scratch in `/tmp/issue592_*` with `uv venv --python 3.12` and deleted immediately after recording measurements. Wall times reflect warm local `uv` wheel cache for previously cached wheels (the incremental `eegprep` step downloaded `eegprep` 10.5 MiB, `sqlalchemy` 4.5 MiB, `debugpy` 3.8 MiB, `pyedflib` 2.7 MiB, and built `docopt 0.6.2`).

| Install Path | Command | Packages | Disk Size (`du -sh`) | Exact Bytes (`du -sb`) | Install Wall Time | Tutorials / Workflows Covered |
|---|---|---:|---:|---:|---:|---|
| Lightweight metadata-only (`pyarrow`) | `uv pip install pyarrow` | 1 | `181M` | `187,178,926` | `0.24 s` | Static Parquet catalog queries (no PyTorch / MNE / EEGDash) |
| Base `eegdash` | `uv pip install -e .` | 113 | `6.0G` | `6,333,955,072` | `1.80 s` | Quickstart Python + MNE read, Tutorial 00, Tutorial 02 |
| Tutorial 10 (`eegdash` + pinned EEGPrep) | `uv pip install "eegprep[eeglabio]>=0.2.23,<0.3"` (on base) | 162 (+49) | `6.2G` (+`175 MiB`) | `6,517,916,882` (+`183,961,810`) | `+2.79 s` (`4.59 s` total) | Tutorials 00, 02, and 10 (EEGPrep offset + CAR preprocessing) |

### Key Footprint Findings

- Base `eegdash` is **33.8x larger** than a `pyarrow`-only metadata environment (`6.0 GiB` vs `181 MiB`).
- On Linux x86_64, `nvidia/` (`3.2G`), `torch/` (`1.2G`), and `triton/` (`967M`) account for **~5.35 GiB (~89%)** of the base `eegdash` install (`llvmlite` 172M, `scipy` 94M, `pandas` 55M, `sympy` 43M, `sklearn` 38M, `numpy` 35M, `botocore` 32M, `matplotlib` 30M).
- Base `eegdash` installs `braindecode==2.1.0`, `eeglabio==0.1.4`, `matplotlib==3.11.2`, `mne==1.14.0.dev300+gb013b6495`, `mne-bids==0.22.0.dev3+g0240ab388`, `nemar-py==0.4.0`, `numba==0.68.1`, `numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `torch==2.16.0`. It does **not** install `pyarrow` or `eegprep`.

## 2. Tutorials 00, 02, and 10 Verification in Clean Environments

All runs used `MPLBACKEND=Agg`, `EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash`, and `MNE_DATA=/home/molin/eegdash_swarm_cache/mne_data` with explicit `timeout 180`.

| Tutorial Script | Environment | Exit Code | Wall Time | Result / First Missing Dependency |
|---|---|---:|---:|---|
| `examples/tutorials/00_start_here/plot_00_first_search.py` | Clean base `eegdash` (`-e .`) | `0` | `7.14 s` | **PASS** — metadata-only `EEGDash().find()` cohort + discovery queries succeeded. |
| `examples/tutorials/00_start_here/plot_02_dataset_to_dataloader.py` | Clean base `eegdash` (`-e .`) | `0` | `14.50 s` (cold) / `11.30 s` (warm) | **PASS** — downloaded `sub-1_ses-0_task-ssvep_run-0_eeg.set` (`6.71 MiB`) + BIDS sidecars and printed `Batch axes (examples, channels, samples): (16, 8, 1024)`. |
| `examples/tutorials/10_core_workflow/plot_10_preprocess_and_window.py` | Clean base `eegdash` (`-e .`) | `1` | `4.21 s` | **FAIL** — first missing dependency is `eegprep` inside `braindecode.preprocessing.eegprep_preprocess._apply_op` (`RuntimeError: The eegprep package is required to use the EEGPrep preprocessor...`). |
| `examples/tutorials/10_core_workflow/plot_10_preprocess_and_window.py` | Base `eegdash` + `"eegprep[eeglabio]>=0.2.23,<0.3"` (`eegprep==0.2.23`, `eeglabio==0.1.4`) | `0` | `11.85 s` | **PASS** — `RemoveDCOffset` + `RemoveCommonAverageReference`, sample-grid assertion, annotation restoration, plotting, and 4-second windowing all succeeded. |

### Dependency Trap Documented

Braindecode's runtime error message advises running unpinned `pip install eegprep[eeglabio]` (or `pip install braindecode[eegprep]`). As noted in `pyproject.toml`, `eegprep>=0.3` dropped the top-level `utils` module that Braindecode calls (`eegprep.utils.round_mat`), so users following Tutorial 10 **must** install the pinned range `"eegprep[eeglabio]>=0.2.23,<0.3"` (which resolves `eegprep==0.2.23`). This exact command is now surfaced directly in `docs/source/tutorials/quickstart.rst` alongside the `:ref:`EEGPrep <install_pip>`` link.

## 3. Lightweight Parquet Catalog Query vs `EEGDash().find()` Parity and Small MNE Read

Verified with:

```bash
PYTHONPATH="$PWD" EEGDASH_CACHE_DIR=/home/molin/eegdash_swarm_cache/eegdash \
  /home/molin/.venv-eegdash-swarm/bin/python \
  scripts/replication_2026/verify_592_quickstart_parquet.py
```

- **Pinned Parquet URL:** `https://data.eegdash.org/static/catalog/eegdash/v1/20261230T002000Z-8895416528/records/nm000118.parquet`
- **Checksum & size check:** Verified `11,654` bytes and SHA-256 `9652c12ba6a3955b2b335340585c3617a6acdf48828bca5116e6ddb7ccdbd93b` against `https://data.eegdash.org/api/eegdash/catalog/lock.json`.
- **Recording ID & metadata parity (`data_name`, `bidspath`, `dataset`, `subject`, `session`, `run`, `task`, `bids_relpath`, `nchans`, `ntimes`, `sampling_frequency`):**
  - `quickstart_single` (`sub-1`, `ses-0`, `run-0`, `ssvep`): **1 / 1 exact match** (`nm000118_sub-1_ses-0_task-ssvep_run-0_eeg.set`).
  - `tutorial_00_cohort` (`subject: {"$in": ["1", "2", "3"]}`): **3 / 3 exact match** (`sub-1`, `sub-2`, `sub-3`).
  - `dataset_full` (`dataset: "nm000118"`): **9 / 9 exact match** (`sub-1` through `sub-9`).
- **One-second MNE / NumPy read (`EEGDashDataset` -> `raw.get_data(start=0, stop=int(sfreq))`):**
  - Recording: `nm000118_sub-1_ses-0_task-ssvep_run-0_eeg.set`
  - Array shape & dtype: `(8, 256)`, `float64`, `sfreq = 256.0 Hz`
  - Channels: `['PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']` (100% match with Parquet `ch_names`)
  - Sample statistics: finite, non-constant (`min = -29.8722 uV`, `max = 50.2641 uV`, `std = 10.7656 uV`).
- All three quickstart snippets in `docs/source/tutorials/quickstart.rst` (the `pyarrow`-only query, `EEGDash().find`, and 1-second `EEGDashDataset` read) were also executed verbatim in their respective clean `/tmp/issue592_*` venvs.

## 4. Copy-Button Prompt Regex Audit and Fix

- **Historical failure mode:** Before commit `ffca8c36`, `docs/source/conf.py` set `copybutton_prompt_text = r">>> |\\$ |# "`. Because `sphinx-copybutton` treats any line matching `copybutton_prompt_text` as a prompt-only block (`copybutton_only_copy_prompt_lines=True` by default), matching `# ` stripped `# ` from Python comments and dropped surrounding non-comment Python statements when copying.
- **Gap in `ffca8c36`:** `r">>> |\.\.\. |\$ "` removed `# `, but did not strip IPython prompts (`In [1]: `, `   ...: `).
- **Updated configuration in `docs/source/conf.py`:**
  ```python
  copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: "
  copybutton_prompt_is_regexp = True
  ```
  Note: the optional ` {5,8}: ` IPython output-continuation pattern was intentionally **excluded** because a full-tree scan of `docs/source/**/*.rst` showed it would false-match indented shell `:` no-op lines in `docs/source/corpus/pretraining_reve.rst:218-219`.
- **Verification:** `tests/unit_tests/test_docs_copybutton_592.py` (`22 passed`) reads `copybutton_prompt_text` directly from `docs/source/conf.py`, verifies interactive prompts (`>>> `, `... `, `$ `, `In [1]: `, `In [12]: `, `   ...: `) are stripped while comments (`# ...`, indented `# ...`, `#!`, `# %%`) survive untouched, and asserts 100% preservation across every `.. code-block::` in `docs/source/tutorials/quickstart.rst` and every code cell in Tutorials 00, 02, and 10.

## 5. AWS Open Data Registry Tutorial URL (`awslabs/open-data-registry`)

Current entry in `awslabs/open-data-registry/blob/main/datasets/eegdash.yaml#L41-L46`:

```yaml
DataAtWork:
  Tutorials:
    - Title: Deep Learning on EEGDash Data example
      URL: https://eegdash.org
      AuthorName: SCCN
      AuthorURL: https://github.com/sccn
```

### Live URL Probe Results (2026-12-30)

| URL | HTTP Status | Notes |
|---|---:|---|
| `https://eegdash.org/generated/auto_examples/tutorials/00_start_here/plot_02_dataset_to_dataloader.html` | `200` | Rendered Sphinx-Gallery page for Tutorial 02 (`nm000118` -> PyTorch `DataLoader`). |
| `https://eegdash.org/tutorials/quickstart.html` | `200` | Rendered Quick Start page (Parquet query -> `EEGDash().find()` -> 1s MNE read). |
| `https://eegdash.org/v0.9.1/tutorials/quickstart.html` / `https://eegdash.org/0.9.1/tutorials/quickstart.html` | `404` | `eegdash.org` currently deploys a single unversioned docs root (no versioned path prefix). |
| `https://github.com/eegdash/EEGDash/blob/v0.9.1/examples/tutorials/00_start_here/plot_02_dataset_to_dataloader.py` | `200` | Immutable, version-pinned source URL for the tested Tutorial 02 script at tag `v0.9.1`. |

### Recommended Update for `datasets/eegdash.yaml#L41-L46`

Point the primary rendered deep-learning tutorial directly at the tested Tutorial 02 page (or pair the rendered Quick Start / Tutorial 02 URLs with the immutable versioned GitHub tag URL once the next release tag is cut; today `v0.9.1` is the latest published tag):

```yaml
DataAtWork:
  Tutorials:
    - Title: From EEGDash to a PyTorch DataLoader (Tutorial 02)
      URL: https://eegdash.org/generated/auto_examples/tutorials/00_start_here/plot_02_dataset_to_dataloader.html
      AuthorName: SCCN
      AuthorURL: https://github.com/sccn
    - Title: EEGDash Quick Start (Parquet catalog query and first EEG read)
      URL: https://eegdash.org/tutorials/quickstart.html
      AuthorName: SCCN
      AuthorURL: https://github.com/sccn
    - Title: Deep Learning DataLoader Tutorial Source (pinned v0.9.1)
      URL: https://github.com/eegdash/EEGDash/blob/v0.9.1/examples/tutorials/00_start_here/plot_02_dataset_to_dataloader.py
      AuthorName: SCCN
      AuthorURL: https://github.com/sccn
```

If `eegdash.org` later enables versioned doc deployments (e.g. `/v0.9.2/...`), replace the unversioned `eegdash.org` links with the corresponding versioned URL.
