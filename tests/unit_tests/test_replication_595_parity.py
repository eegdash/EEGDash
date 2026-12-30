"""Offline unit and regression tests for Issue #595 parity verification."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mne
import mne_bids
import moabb.datasets.bnci.base as bnci_base
import moabb.datasets.gigadb as moabb_gigadb
import numpy as np
import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "replication_2026"
    / "verify_parity_595.py"
)


def _load_parity_module():
    spec = importlib.util.spec_from_file_location("verify_parity_595", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


parity = _load_parity_module()


def test_join_trial_events_exact_and_unmatched_denominator():
    """Matched, missing, extra, and mismatched trials stay in union denominator."""
    k1 = parity.TrialKey("nm000139", "1", "0train", "0", 250)
    k2 = parity.TrialKey("nm000139", "1", "0train", "0", 2253)
    k3 = parity.TrialKey("nm000139", "1", "0train", "0", 4171)
    k4 = parity.TrialKey("nm000139", "1", "0train", "0", 6123)

    source = [(k1, "tongue"), (k2, "feet"), (k3, "right_hand")]
    bids = [(k1, "tongue"), (k2, "left_hand"), (k4, "left_hand")]

    res = parity.join_trial_events(source, bids)
    assert res["n_source"] == 3
    assert res["n_bids"] == 3
    assert res["total_union_keys"] == 4
    assert res["matched_exact"] == 1
    assert res["n_label_mismatches"] == 1
    assert res["n_source_only"] == 1
    assert res["n_bids_only"] == 1
    assert res["exact_match_rate"] == pytest.approx(1 / 4)


def test_join_trial_events_perfect_match():
    """Identical trial lists yield 1.0 exact_match_rate and zero discrepancies."""
    keys = [
        (parity.TrialKey("nm000245", "1", "0", "0", 1023 + i * 3584), lbl)
        for i, lbl in enumerate(["left_hand", "right_hand", "left_hand"])
    ]
    res = parity.join_trial_events(keys, list(keys))
    assert res["total_union_keys"] == 3
    assert res["matched_exact"] == 3
    assert res["exact_match_rate"] == 1.0
    assert res["n_label_mismatches"] == 0
    assert res["n_source_only"] == 0
    assert res["n_bids_only"] == 0


def test_join_trial_events_duplicate_keys_keep_rate_bounded():
    """Duplicate composite keys keep exact_match_rate <= 1.0 and are reported."""
    k1 = parity.TrialKey("nm000139", "1", "0train", "0", 250)
    k2 = parity.TrialKey("nm000139", "1", "0train", "0", 2253)
    source = [(k1, "tongue"), (k1, "tongue"), (k2, "feet")]
    bids = [(k1, "tongue"), (k1, "tongue"), (k2, "feet")]

    res = parity.join_trial_events(source, bids)
    assert res["n_duplicate_keys"] == 1
    assert res["total_union_keys"] == 2
    assert res["matched_exact"] == 2
    assert 0.0 <= res["exact_match_rate"] <= 1.0
    assert res["exact_match_rate"] == 1.0


@pytest.mark.parametrize(
    ("nm139_val2", "nm245_val2", "expected_opposite"),
    [
        ({"left_hand"}, {"right_hand"}, True),
        ({"right_hand"}, {"right_hand"}, False),
        ({"left_hand"}, {"left_hand"}, False),
    ],
)
def test_check_value_2_hand_inversion(nm139_val2, nm245_val2, expected_opposite):
    """Guard verifies local numeric value 2 denotes opposite hands across studies."""
    nm139_map = {1: {"feet"}, 2: nm139_val2, 3: {"right_hand"}, 4: {"tongue"}}
    nm245_map = {1: {"left_hand"}, 2: nm245_val2}
    res = parity.check_value_2_hand_inversion(nm139_map, nm245_map)
    assert res["value_2_denotes_opposite_hands"] is expected_opposite


def test_read_events_tsv_detects_utf8_bom(tmp_path: Path):
    """UTF-8 BOM in Cho2017 events.tsv is detected and stripped cleanly."""
    content = "onset\tduration\ttrial_type\tvalue\tsample\n1.998046875\t3.0\tleft_hand\t1\t1023\n"
    bom_file = tmp_path / "with_bom_events.tsv"
    bom_file.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
    plain_file = tmp_path / "plain_events.tsv"
    plain_file.write_text(content, encoding="utf-8")

    df_bom, has_bom = parity.read_events_tsv(bom_file)
    df_plain, has_plain_bom = parity.read_events_tsv(plain_file)

    assert has_bom is True
    assert has_plain_bom is False
    assert list(df_bom.columns) == [
        "onset",
        "duration",
        "trial_type",
        "value",
        "sample",
    ]
    assert parity.extract_value_to_trial_type_map(df_bom) == {1: {"left_hand"}}
    assert df_bom.equals(df_plain)


@pytest.mark.parametrize(
    ("interval_start_s", "expect_double_shift", "expected_delta_s"),
    [
        (2.0, True, 2.0),
        (0.0, False, 0.0),
    ],
)
def test_detect_double_cue_shift(
    interval_start_s: float, expect_double_shift: bool, expected_delta_s: float
):
    """Detects double cue-shift risk on BNCI2014_001 (+2s) and absence on Cho2017 (0s)."""
    src = np.array([1.0, 9.012, 16.684], dtype=np.float64)
    bids = src.copy()
    bd = src + interval_start_s

    res = parity.detect_double_cue_shift(
        source_trigger_onsets_s=src,
        bids_onsets_s=bids,
        braindecode_moabb_onsets_s=bd,
        moabb_interval_start_s=interval_start_s,
    )
    assert res["bids_aligned_to_source_trigger"] is True
    assert res["braindecode_already_shifted_by_interval_start"] is True
    assert (
        res["double_cue_shift_risk_if_interval_reapplied_to_braindecode"]
        is expect_double_shift
    )
    assert res["double_shift_error_s"] == pytest.approx(expected_delta_s)
    assert res["median_braindecode_minus_bids_s"] == pytest.approx(expected_delta_s)


def test_detect_double_cue_shift_empty_raises():
    """Empty onset arrays raise ValueError rather than producing silent NaNs."""
    with pytest.raises(ValueError, match="empty onset"):
        parity.detect_double_cue_shift(
            source_trigger_onsets_s=np.array([]),
            bids_onsets_s=np.array([]),
            braindecode_moabb_onsets_s=np.array([]),
            moabb_interval_start_s=2.0,
        )


def test_decompose_residuals_bnci_quantization_and_edge_padding():
    """BNCI-like 24-bit quantization + 15-sample edge padding decomposes cleanly."""
    rng = np.random.default_rng(42)
    sfreq = 250.0
    n_ch, n_up = 4, 1000
    ref = rng.normal(0.0, 20e-6, size=(n_ch, n_up))
    quant_noise = rng.uniform(-5e-12, 5e-12, size=(n_ch, n_up))
    cand_core = ref + quant_noise
    edge_pad = np.repeat(cand_core[:, -1:], 15, axis=1)
    cand = np.hstack([cand_core, edge_pad])

    res = parity.decompose_signal_residuals(
        ref, cand, sfreq=sfreq, trim_candidate_tail=15
    )
    before = res["stages"]["before_transforms"]
    after = res["stages"]["after_padding_trim"]

    assert before["length_diff_samples"] == 15
    assert after["length_diff_samples"] == 0
    assert res["padding_info"]["trimmed_samples"] == 15
    assert res["padding_info"]["tail_is_constant_edge_repeat"] is True
    assert res["padding_info"]["tail_is_all_zero"] is False
    assert after["max_abs_error_v"] < 1e-10
    assert after["min_channel_corr"] > 0.999999999


def test_decompose_residuals_cho_scale_dc_offset_and_truncation():
    """Cho2017-like uV scale, DC offset, zero buffer, and -500 truncation decompose cleanly."""
    rng = np.random.default_rng(7)
    sfreq = 512.0
    n_ch, n_half, buf = 4, 2048, 500
    dc_uv = np.array([[900_000.0], [-500_000.0], [620_000.0], [100_000.0]])
    left_uv = dc_uv + rng.normal(0.0, 30.0, size=(n_ch, n_half))
    right_uv = (dc_uv + 500.0) + rng.normal(0.0, 30.0, size=(n_ch, n_half))

    ref_uv = np.hstack([left_uv, np.zeros((n_ch, buf)), right_uv])

    left_dm_v = (left_uv - left_uv.mean(axis=1, keepdims=True)) * 1e-6
    right_dm_v = (right_uv - right_uv.mean(axis=1, keepdims=True)) * 1e-6
    cand_full = np.hstack([left_dm_v, np.zeros((n_ch, buf)), right_dm_v])
    # Simulate 500-sample BDF tail truncation + 5 nV quantization noise.
    cand_trunc = cand_full[:, :-500] + rng.uniform(
        -5e-9, 5e-9, size=(n_ch, cand_full.shape[1] - 500)
    )

    res = parity.decompose_signal_residuals(
        ref_uv,
        cand_trunc,
        sfreq=sfreq,
        scale_factor=1e-6,
        demean_segments=[(0, n_half), (n_half + buf, cand_trunc.shape[1])],
    )
    s0 = res["stages"]["before_transforms"]
    s1 = res["stages"]["after_unit_scale"]
    s2 = res["stages"]["after_demeaning"]

    assert s0["max_abs_error_v"] > 1e5
    assert s1["max_abs_error_v"] == pytest.approx(0.9, abs=0.05)
    assert s1["length_diff_samples"] == -500
    assert s2["max_abs_error_v"] < 1e-7
    assert s2["min_channel_corr"] > 0.999999


def test_compute_array_metrics_rejects_mismatched_channels():
    """Channel count mismatch raises ValueError."""
    with pytest.raises(ValueError, match="Channel count mismatch"):
        parity.compute_array_metrics(
            np.zeros((2, 100)), np.zeros((3, 100)), sfreq=250.0
        )


def test_standard_montage_compat_resolves_and_restores():
    """MNE 1.14 montage shim resolves standard_1005 and restores all 4 targets."""
    orig_targets = (
        mne.channels.make_standard_montage,
        mne.channels.montage.make_standard_montage,
        bnci_base.make_standard_montage,
        moabb_gigadb.make_standard_montage,
    )
    with parity.standard_montage_compat():
        montage = mne.channels.make_standard_montage("standard_1005")
        assert "Cz" in montage.ch_names

    assert (
        mne.channels.make_standard_montage,
        mne.channels.montage.make_standard_montage,
        bnci_base.make_standard_montage,
        moabb_gigadb.make_standard_montage,
    ) == orig_targets

    with pytest.raises(RuntimeError, match="boom"):
        with parity.standard_montage_compat():
            raise RuntimeError("boom")

    assert (
        mne.channels.make_standard_montage,
        mne.channels.montage.make_standard_montage,
        bnci_base.make_standard_montage,
        moabb_gigadb.make_standard_montage,
    ) == orig_targets


def test_scoped_upstream_moabb_env_sets_and_restores(monkeypatch, tmp_path: Path):
    """Scoped env context sets MOABB/MNE vars and restores/pops on normal & error exit."""
    monkeypatch.setenv("MNE_DATA", "/orig/mne_data")
    monkeypatch.delenv("MNE_DATASETS_BNCI_PATH", raising=False)
    monkeypatch.delenv("MNE_DATASETS_GIGADB_PATH", raising=False)
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "auto")

    target = tmp_path / "isolated_upstream"
    with parity.scoped_upstream_moabb_env(target):
        assert os.environ["MNE_DATA"] == str(target)
        assert os.environ["MNE_DATASETS_BNCI_PATH"] == str(target)
        assert os.environ["MNE_DATASETS_GIGADB_PATH"] == str(target)
        assert os.environ["MOABB_DOWNLOAD_PROVIDER"] == "upstream"

    assert os.environ["MNE_DATA"] == "/orig/mne_data"
    assert "MNE_DATASETS_BNCI_PATH" not in os.environ
    assert "MNE_DATASETS_GIGADB_PATH" not in os.environ
    assert os.environ["MOABB_DOWNLOAD_PROVIDER"] == "auto"

    with pytest.raises(RuntimeError, match="env-err"):
        with parity.scoped_upstream_moabb_env(target):
            raise RuntimeError("env-err")

    assert os.environ["MNE_DATA"] == "/orig/mne_data"
    assert "MNE_DATASETS_BNCI_PATH" not in os.environ
    assert "MNE_DATASETS_GIGADB_PATH" not in os.environ
    assert os.environ["MOABB_DOWNLOAD_PROVIDER"] == "auto"


def test_run_full_verification_requires_upstream_provider(monkeypatch, tmp_path: Path):
    """Refuses conversion run unless MOABB_DOWNLOAD_PROVIDER is explicitly 'upstream'."""
    monkeypatch.setenv("MOABB_DOWNLOAD_PROVIDER", "nemar")
    with pytest.raises(RuntimeError, match="MOABB_DOWNLOAD_PROVIDER=upstream"):
        parity.run_full_verification(
            eegdash_cache=tmp_path,
            upstream_cache=tmp_path,
            bnci_subjects=[1],
            cho_subjects=[1],
            paradigm_subjects_bnci=[1],
            paradigm_subjects_cho=[1],
        )


def test_compare_readers_on_synthetic_bids_bdf(tmp_path: Path):
    """Reader comparison returns exact 0.0 V parity on a real BDF + BIDS round-trip."""
    rng = np.random.default_rng(123)
    sfreq = 250.0
    data = rng.normal(0.0, 20e-6, size=(3, 500))
    info = mne.create_info(["C3", "Cz", "C4"], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=[0.4, 1.2],
            duration=[0.5, 0.5],
            description=["left_hand", "right_hand"],
        )
    )

    bids_root = tmp_path / "bids_ds"
    bids_path = mne_bids.BIDSPath(
        subject="1",
        session="0",
        task="imagery",
        run="0",
        datatype="eeg",
        root=bids_root,
    )
    written = mne_bids.write_raw_bids(
        raw,
        bids_path=bids_path,
        format="EDF",
        allow_preload=True,
        overwrite=True,
        verbose="ERROR",
    )
    # Use BDF-like stub: compare_readers_on_recording reads BDF; write a BDF directly too.
    bdf_path = written.fpath.with_suffix(".bdf")
    mne.export.export_raw(
        str(bdf_path), raw, fmt="bdf", overwrite=True, verbose="ERROR"
    )
    written.fpath.unlink()
    bdf_bids_path = written.copy().update(extension=".bdf")

    raw_loaded = mne_bids.read_raw_bids(bdf_bids_path, verbose="ERROR")
    rec = SimpleNamespace(
        raw=raw_loaded,
        bidspath=bdf_bids_path,
        filecache=bdf_path,
        description={"subject": "1", "session": "0", "run": "0"},
    )
    row = parity.compare_readers_on_recording(rec)
    assert row["max_abs_error_ed_vs_mb_v"] == 0.0
    assert row["max_abs_error_ed_vs_bdf_v"] == 0.0
    assert row["ch_names_equal_mb"] is True
    assert row["ch_names_equal_bdf"] is True
    assert row["sfreq_equal_mb_bdf"] is True
    assert row["n_times_equal_mb_bdf"] is True
    assert len(row["bdf_sha256"]) == 64
