"""Offline unit tests for Issue #596 ST-EEGFormer EEGPT replication script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import mne
import moabb.datasets.bnci.base as bnci_base
import numpy as np
import pytest
import torch

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "replication_2026"
    / "repro_iclr_596_steegformer.py"
)


def _load_repro_module():
    module_name = "repro_iclr_596_steegformer"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_synthetic_bids_raw(
    sfreq: float = 250.0,
    duration_s: float = 40.0,
    channels: tuple[str, ...] | None = None,
) -> mne.io.RawArray:
    """Create a deterministic synthetic 22-channel raw with BIDS-style annotations."""
    mod = _load_repro_module()
    ch_names = list(channels or mod.BCI_IV2A_CHANNELS)
    n_samples = int(round(duration_s * sfreq))
    rng = np.random.default_rng(123)
    data_volts = rng.normal(0.0, 15e-6, size=(len(ch_names), n_samples))
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data_volts, info, verbose=False)
    annotations = mne.Annotations(
        onset=[1.0, 9.012, 16.684, 24.492],
        duration=[4.0, 4.0, 4.0, 4.0],
        description=["tongue", "feet", "right_hand", "left_hand"],
    )
    raw.set_annotations(annotations)
    return raw


def test_config_window_and_scaling_invariants():
    """Verify STEEGFormer BCI-IV-2a config: 22 ch x 1024 samples @ 256 Hz."""
    mod = _load_repro_module()
    cfg = mod.STEEGFormerConfig()

    assert cfg.n_channels == 22
    assert cfg.channels[0] == "Fz"
    assert cfg.channels[-1] == "POz"
    assert cfg.resample_sfreq == 256
    assert cfg.tmin_s == 2.0
    assert cfg.tmax_s == 6.0
    assert cfg.window_seconds == pytest.approx(4.0)
    assert cfg.n_times == 1024
    assert cfg.n_patches == 16
    assert cfg.volts_to_eegpt_scale == pytest.approx(1000.0)


def test_bids_trial_start_plus_cue_window_reconciliation():
    """Verify BIDS onset reconciliation matches trial-start + [2, 6) s @ 256 Hz."""
    mod = _load_repro_module()
    cfg = mod.STEEGFormerConfig()
    raw = _make_synthetic_bids_raw(sfreq=250.0, duration_s=40.0)

    samples_250, labels = mod.reconcile_bids_trial_events(raw)
    assert samples_250 == [250, 2253, 4171, 6123]
    assert labels == ["tongue", "feet", "right_hand", "left_hand"]

    data_mv, orig_sfreq, pre_uv = mod.preprocess_continuous_raw(raw, cfg)
    assert orig_sfreq == pytest.approx(250.0)
    assert pre_uv.shape == (22, 10000)
    assert data_mv.shape[0] == 22
    assert data_mv.shape[1] == int(round(40.0 * 256))

    x, y, trial_ids = mod.extract_trial_windows_from_events(
        data_mv=data_mv,
        event_samples_orig=samples_250,
        event_labels=labels,
        orig_sfreq=orig_sfreq,
        cfg=cfg,
        trial_id_prefix="sub-1_ses-0train_run-0",
    )
    assert x.shape == (4, 22, 1024)
    assert x.dtype == np.float32
    assert y.tolist() == [3, 2, 1, 0]
    assert trial_ids == [
        "sub-1_ses-0train_run-0_trial-00",
        "sub-1_ses-0train_run-0_trial-01",
        "sub-1_ses-0train_run-0_trial-02",
        "sub-1_ses-0train_run-0_trial-03",
    ]

    # Verify exact slice alignment against manual [t0 + 512 : t0 + 1536]
    t0_first = int(np.rint(250 * 256.0 / 250.0))
    np.testing.assert_allclose(
        x[0], data_mv[:, t0_first + 512 : t0_first + 1536].astype(np.float32)
    )


@pytest.mark.parametrize(
    ("bad_samples", "bad_labels", "match"),
    [
        ([250, 500], ["left_hand"], "Length mismatch"),
        ([250], ["unknown_class"], "Unknown class label"),
        ([9950], ["left_hand"], "exceeds signal length"),
    ],
)
def test_extract_trial_windows_rejects_invalid_inputs(bad_samples, bad_labels, match):
    """Ensure malformed event tables or truncated windows fail loudly."""
    mod = _load_repro_module()
    cfg = mod.STEEGFormerConfig()
    data_mv = np.zeros((22, 10240), dtype=np.float64)

    with pytest.raises(ValueError, match=match):
        mod.extract_trial_windows_from_events(
            data_mv=data_mv,
            event_samples_orig=bad_samples,
            event_labels=bad_labels,
            orig_sfreq=250.0,
            cfg=cfg,
            trial_id_prefix="sub-1_ses-0train_run-0",
        )


def test_model_architecture_and_parameter_freezing_invariants():
    """Verify learned 22->22 projection, frozen encoder, and trainable probe head."""
    mod = _load_repro_module()
    cfg = mod.STEEGFormerConfig()
    mod.set_deterministic_seed(0)

    model = mod.STEEGFormerEEGPT(cfg)
    model.train(True)
    summary = mod.verify_parameter_freezing(model)

    assert not model.eegpt.target_encoder.training
    assert all(not p.requires_grad for p in model.eegpt.target_encoder.parameters())
    assert all(p.requires_grad for p in model.chan_conv.parameters())
    assert all(p.requires_grad for p in model.eegpt.final_layer.parameters())
    assert summary["trainable_proj_params"] == 22 * 22 + 22
    assert summary["trainable_head_params"] == (2048 * 16 + 16) + (256 * 4 + 4)
    assert summary["trainable_total_params"] == 34318
    assert summary["frozen_encoder_params"] > 20_000_000

    # Verify forward shape and that backward updates only projection + probe
    x = torch.randn(2, 22, 1024)
    logits = model(x)
    assert logits.shape == (2, 4)
    logits.sum().backward()

    assert all(p.grad is None for p in model.eegpt.target_encoder.parameters())
    assert all(p.grad is not None for p in model.chan_conv.parameters())
    assert all(p.grad is not None for p in model.eegpt.final_layer.parameters())


def test_deterministic_seeding_and_cosine_warmup_schedule():
    """Verify deterministic training step repeatability and LR schedule endpoints."""
    mod = _load_repro_module()
    cfg = mod.STEEGFormerConfig(
        epochs=2, warmup_epochs=1, batch_size=4, lr=1e-3, seed=7
    )

    assert mod.cosine_warmup_lr(0.0, 100, 10, 1e-3, 1e-6) == pytest.approx(0.0)
    assert mod.cosine_warmup_lr(10.0, 100, 10, 1e-3, 1e-6) == pytest.approx(1e-3)
    assert mod.cosine_warmup_lr(100.0, 100, 10, 1e-3, 1e-6) == pytest.approx(1e-6)

    rng = np.random.default_rng(42)
    train_x = rng.normal(0.0, 0.01, size=(8, 22, 1024)).astype(np.float32)
    train_y = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    test_x = rng.normal(0.0, 0.01, size=(4, 22, 1024)).astype(np.float32)
    test_y = np.array([0, 1, 2, 3], dtype=np.int64)
    subject_data = mod.SubjectSessionData(
        subject=1,
        route="synthetic",
        train_x=train_x,
        train_y=train_y,
        train_ids=[f"tr-{i}" for i in range(8)],
        test_x=test_x,
        test_y=test_y,
        test_ids=[f"te-{i}" for i in range(4)],
        pre_resample_runs={},
    )

    res_a = mod.train_and_evaluate_subject(
        subject_data, encoder_state=None, cfg=cfg, device=torch.device("cpu")
    )
    res_b = mod.train_and_evaluate_subject(
        subject_data, encoder_state=None, cfg=cfg, device=torch.device("cpu")
    )
    assert res_a["preds"] == res_b["preds"]
    assert res_a["test_loss"] == pytest.approx(res_b["test_loss"], abs=1e-6)


def test_paired_tensor_parity_and_diagonal_aggregation():
    """Verify tensor parity checks, prediction agreement, and mean/std aggregation."""
    mod = _load_repro_module()
    rng = np.random.default_rng(0)
    x_ref = rng.normal(0.0, 0.02, size=(8, 22, 1024)).astype(np.float32)
    x_alt = x_ref + np.float32(1e-5)
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    ids = [f"sub-1_ses-1test_run-0_trial-{i:02d}" for i in range(8)]

    parity = mod.compute_tensor_parity(x_ref, y, ids, x_alt, y, ids)
    assert parity["shape"] == [8, 22, 1024]
    assert parity["trial_ids_identical"] is True
    assert parity["labels_identical"] is True
    assert parity["max_abs_diff_mv"] == pytest.approx(1e-5, abs=1e-6)
    assert parity["pearson_corr"] > 0.999999

    agree = mod.compare_predictions([0, 1, 2, 3], [0, 1, 2, 0])
    assert agree == {"n_identical": 3, "n_trials": 4, "agreement_rate": 0.75}

    records = [
        {
            "subject": 1,
            "upstream_bnci": {
                "balanced_acc": 0.60,
                "accuracy": 0.60,
                "cohen_kappa": 0.4667,
                "test_loss": 1.10,
                "runtime_s": 10.0,
            },
            "eegdash_nm000139": {
                "balanced_acc": 0.62,
                "accuracy": 0.62,
                "cohen_kappa": 0.4933,
                "test_loss": 1.05,
                "runtime_s": 11.0,
            },
            "prediction_agreement": {
                "n_identical": 270,
                "n_trials": 288,
                "agreement_rate": 270 / 288,
            },
        },
        {
            "subject": 2,
            "upstream_bnci": {
                "balanced_acc": 0.40,
                "accuracy": 0.40,
                "cohen_kappa": 0.20,
                "test_loss": 1.40,
                "runtime_s": 12.0,
            },
            "eegdash_nm000139": {
                "balanced_acc": 0.38,
                "accuracy": 0.38,
                "cohen_kappa": 0.1733,
                "test_loss": 1.45,
                "runtime_s": 13.0,
            },
            "prediction_agreement": {
                "n_identical": 260,
                "n_trials": 288,
                "agreement_rate": 260 / 288,
            },
        },
    ]
    summary = mod.aggregate_diagonal_results(records)
    assert summary["n_subjects"] == 2
    assert summary["upstream_bnci"]["balanced_acc_mean"] == pytest.approx(0.50)
    assert summary["upstream_bnci"]["balanced_acc_std"] == pytest.approx(0.10)
    assert summary["eegdash_nm000139"]["balanced_acc_mean"] == pytest.approx(0.50)
    assert summary["comparison"]["balanced_acc_delta_mean"] == pytest.approx(0.0)
    assert summary["comparison"]["max_abs_balanced_acc_delta"] == pytest.approx(0.02)
    assert summary["comparison"]["total_identical_predictions"] == 530
    assert summary["comparison"]["total_test_trials"] == 576
    assert summary["comparison"]["overall_prediction_agreement"] == pytest.approx(
        530 / 576
    )


def test_moabb_montage_shim_restores_original_callable():
    """Verify montage shim maps standard_1005 -> fsaverage_1005 and restores."""
    mod = _load_repro_module()
    orig_mne = mne.channels.make_standard_montage
    orig_bnci = bnci_base.make_standard_montage

    with mod.MoabbStandard1005MontageShim():
        montage = mne.channels.make_standard_montage("standard_1005")
        assert len(montage.ch_names) > 0
        montage_bnci = bnci_base.make_standard_montage("standard_1005")
        assert len(montage_bnci.ch_names) == len(montage.ch_names)

    assert mne.channels.make_standard_montage is orig_mne
    assert bnci_base.make_standard_montage is orig_bnci
