# Issue #584: Reader Repair Trace & Preservation Verification

## Overview

`eegdash/dataset/repair_trace.py` adds structured, machine-readable repair
traces to `EEGDashRaw` (`ds.repair_trace`) and EEGLAB reader fallbacks
(`eegdash/io/eeglab.py`) without altering existing return types or mutating
original recording bytes on disk.

Each `RecordingRepairTrace` is keyed by `recording_id`, `recording_path`, and
the SHA-256 digest (`input_sha256`). On the hot path (`EEGDashRaw._ensure_raw`),
only lightweight `os.stat` metadata (`st_size`, `st_mtime_ns`, `st_ino`) is
captured before and after loading—performing **0 `sha256_file` calls** on clean
reads—while `input_sha256` and `post_read_sha256` are computed lazily on demand
in `compute_input_sha256()`, `verify_original_integrity()`, or `to_dict()` /
`to_json()`. Active traces propagate through a thread- and async-safe
`contextvars.ContextVar` (`trace_context`) so clean reads incur no extra repair
work when no fallback triggers.

### Trace Outcomes (`RepairOutcome`)

| Outcome | Meaning |
| --- | --- |
| `unchanged` | Clean input; zero repair rules applied. |
| `full_recovery` | Signal samples, sampling rate, sample count, channel order, positions, and events match the independent clean reference within format tolerance. |
| `partial_recovery` | Full signal, rate, and channel order recovered, while corrupted/missing metadata or annotations were defaulted, clamped, or dropped (e.g., invalid events dropped, negative durations clamped, sidecars bypassed). |
| `truncated` | Complete leading samples recovered from a truncated file without padding; trailing cut samples are omitted with an explicit warning. |
| `partial_selection` | Subset of multi-dataset or multi-split container selected (e.g., first dataset of `ALLEEG`). |
| `failed` | Repair was attempted and refused/failed (`applied=false`) or loading raised a terminal error. |

---

## Per-Rule Preservation & Verification Summary

All rules below are exercised across **Clean** (`outcome="unchanged"`),
**Damaged Recoverable** (`applied=true`), and **Irrecoverable** (either a
rule-level refusal with `attempted=true`, `applied=false`, `outcome="failed"`,
or a terminal failure with `trace.outcome="failed"` and `trace.error` set) test
regimes in `tests/unit_tests/dataset/test_repair_trace_584.py`.

| `rule_id` | Layer | Default Outcome | Original Recording Intact | Preserved Quantities vs. Clean Reference | 3-Case Test Coverage |
| --- | --- | --- | --- | --- | --- |
| `brainvision_pointer_override` | `dataset/base.py` | `full_recovery` | Yes (`.vhdr` untouched) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, events (`go`/`stop` + timing) | Clean / Damaged / Irrecoverable |
| `eeglab_own_fdt_override` | `io/eeglab.py` | `full_recovery` | Yes (`.set` untouched) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, events + timing | Clean / Damaged / Irrecoverable |
| `eeglab_empty_chanlocs_fields` | `io/eeglab.py` | `full_recovery` | Yes (`.set` untouched) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions | Clean / Damaged / Irrecoverable |
| `eeglab_event_missing_type` | `io/eeglab.py` | `partial_recovery` | Yes (`.set` untouched) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, event onset timing (label defaulted to `"n/a"`) | Clean / Damaged / Irrecoverable |
| `eeglab_drop_invalid_events` | `io/eeglab.py` | `partial_recovery` | Yes (`.set` untouched) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, all valid surviving events + timing | Clean / Damaged (empty & negative) / Irrecoverable |
| `eeglab_truncated_salvage` | `io/eeglab.py` | `truncated` | Yes (`.set` untouched) | Complete leading `keep` samples (V), `sfreq`, channel order (no padding) | Clean / Damaged / Irrecoverable (0 samples & `eog=` refusal) |
| `tail_crop_unreadable_samples` | `dataset/base.py` | `truncated` | Yes (`.set` & `.fdt` untouched) | Complete leading `keep` samples (V), `sfreq`, channel order (no padding) | Clean / Damaged / Irrecoverable (0 complete samples) |
| `participants_tsv_id_repair` | `dataset/base.py` (preflight + retry) | `full_recovery` | Yes (primary recording untouched; annex-keyed TSVs skipped) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, events | Clean / Damaged (preflight & retry) / Irrecoverable (annex-protected) |
| `channels_tsv_repair` | `dataset/base.py` (preflight + retry) | `full_recovery` | Yes (primary recording untouched; annex-keyed TSVs skipped) | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, events | Clean / Damaged (preflight & retry) / Irrecoverable (annex-protected) |
| `vhdr_header_regenerate` | `dataset/base.py` | `full_recovery` | Rewrites missing/corrupt non-annex `.vhdr` only; refuses annex placeholders | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, events (sibling/metadata) | Clean / Damaged (sibling & metadata) / Irrecoverable (placeholder & no source) |
| `clamp_negative_annotation_durations` | `dataset/base.py` (BIDS retry + post-load) | `partial_recovery` | Yes | Signal (V), `sfreq`, `n_times`, channel order, 3D positions, event onsets/labels (negative durations clamped to `0.0`) | Clean / Damaged (end-to-end EEGLAB `.set` & post-load) / Irrecoverable |
| `retry_without_events_tsv` | `dataset/base.py` | `partial_recovery` | Yes (sidecar untouched) | Signal (V), `sfreq`, `n_times`, channel order (malformed `events.tsv` skipped in memory) | Clean / Damaged (injected `AssertionError`) / Irrecoverable |
| `direct_reader_fallback` | `dataset/base.py` (centralized `_load_raw_direct_traced`) | `partial_recovery` | Yes | Signal (V), `sfreq`, `n_times`, channel order (BIDS sidecars not applied) | Clean / Damaged (8 fallback triggers incl. projector mismatch) / Irrecoverable (missing `.eeg`) |
| `eeglab_latin1_codec` | `dataset/base.py` | `full_recovery` | Yes | Signal (V), `sfreq`, `n_times`, channel order | Clean / Damaged (injected `TypeError` on real `.set`) / Irrecoverable |
| `edf_latin1_encoding` | `dataset/base.py` | `full_recovery` | Yes | Signal (V), `sfreq`, `n_times`, channel order | Clean / Damaged (injected decode error on real `.edf`) / Irrecoverable |
| `eeglab_alleeg_first_dataset` | `dataset/base.py` | `partial_selection` | Yes | First dataset signal (V), `sfreq`, `n_times`, channel order | Clean / Damaged (injected `NotImplementedError` on `.set`) / Irrecoverable |

### Per-Rule Rollup Totals Schema

`summarize_repair_traces(traces)` aggregates counts per `rule_id` across a batch
of `RecordingRepairTrace` instances with keys:

- `attempted`, `applied`
- `unchanged`, `full_recovery`, `partial_recovery`, `truncated`, `partial_selection`, `failed`
- `verified_preservation` (applied recoveries where `reference_verified is True`)
- `unavailable_reference` (applied recoveries where `reference_verified is None`)

---

## Format Verification Tolerances

| Format | Signal Samples (Volts) | Sampling Rate (`sfreq`) | Sample Count (`n_times`) | Channel Order | 3D Electrode Positions (m) | Event Onset Timing (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean input (all formats) | Exact (`np.testing.assert_array_equal`) | Exact (`abs=0.0`) | Exact | Exact | `rtol=1e-5, atol=1e-5` | `atol=1e-6` |
| BrainVision (`.vhdr`/`.eeg`/`.vmrk`) | `rtol=1e-5, atol=1e-11` (`INT_16` / `IEEE_FLOAT_32` round-trip) | Exact (`abs=0.0`) | Exact | Exact | `rtol=1e-5, atol=1e-5` | `atol=1e-6` |
| EEGLAB (`.set`/`.fdt`, MAT-v5 & v7.3) | `rtol=1e-6, atol=1e-12` (`float32` µV → `float64` V) | Exact (`abs=0.0`) | Exact (or exact `keep` on `truncated`) | Exact | `rtol=1e-5, atol=1e-5` | `atol=1e-6` |
| EDF / BDF (`.edf`/`.bdf`) | `rtol=1e-5, atol=1e-11` (16-bit / 24-bit integer scaling) | Exact (`abs=0.0`) | Exact | Exact | N/A | `atol=1e-6` |

---

## Example Machine-Readable Trace JSON

Captured from a live `EEGDashRaw` read of a damaged `sub-01_task-wake_eeg.set`
whose `EEG.data` field pointed to `sub-01_task-sleep_eeg.fdt` while its own
`sub-01_task-wake_eeg.fdt` existed on disk:

```json
{
  "schema_version": "1.0",
  "recording_id": "ds-example:sub-01/eeg/sub-01_task-wake_eeg.set",
  "recording_path": "/tmp/tmppr60xq_b/ds-example/sub-01/eeg/sub-01_task-wake_eeg.set",
  "input_sha256": "a7bf980c5e7813abea46945372f704c8df78a2060d52d3b6b19485025e6b207b",
  "post_read_sha256": "a7bf980c5e7813abea46945372f704c8df78a2060d52d3b6b19485025e6b207b",
  "original_file_intact": true,
  "outcome": "full_recovery",
  "attempted_count": 1,
  "applied_count": 1,
  "error": null,
  "rules": [
    {
      "rule_id": "eeglab_own_fdt_override",
      "rule_version": "1.0.0",
      "trigger": "eeglab_mismatched_fdt_pointer",
      "attempted": true,
      "applied": true,
      "outcome": "full_recovery",
      "before_summary": {
        "declared_data_file": "sub-01_task-sleep_eeg.fdt",
        "declared_exists": true
      },
      "after_summary": {
        "resolved_data_file": "sub-01_task-wake_eeg.fdt"
      },
      "warnings": [
        "sub-01_task-wake_eeg.set: EEG.data names 'sub-01_task-sleep_eeg.fdt', the data file of another recording; reading sub-01_task-wake_eeg.fdt instead."
      ],
      "reference_verified": true
    }
  ]
}
```
