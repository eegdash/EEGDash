"""Offline unit tests for Issue #598 NeuroAtlas Figure 5b replication."""

from __future__ import annotations

import mne
import numpy as np
import pytest
import torch

from scripts.replication_2026.repro_neurips_598_neuroatlas import (
    BNCI2014_001_CHANNELS,
    BNCI2014_001_SUBJECTS,
    DEFAULT_C_GRID,
    EEGPT_CHANNEL_DICT,
    FIXED_C_VALUE,
    LOSO_SEED,
    EEGPTTransformer,
    _LegacyStandardMontageCompat,
    build_loso_folds,
    chance_normalized_balanced_accuracy,
    compare_paired_predictions,
    compute_tensor_parity,
    extract_eegpt_token_flattened_embeddings,
    extract_target_encoder_state,
    fit_fold_tuned_and_fixed,
    main,
    moabb_bnci_base,
    parse_args,
    run_loso_tuned_and_fixed,
    summarize_loso_folds,
)


def test_build_loso_folds_seed42_no_leakage_and_deterministic() -> None:
    """Verify exact 9-fold LOSO split matches NeuroAtlas loso_split(seed=42)."""
    folds = build_loso_folds(
        BNCI2014_001_SUBJECTS, val_ratio=0.1, random_state=LOSO_SEED
    )
    folds_unsorted = build_loso_folds(
        [9, 3, 7, 1, 5, 2, 8, 4, 6], val_ratio=0.1, random_state=LOSO_SEED
    )
    assert folds == folds_unsorted
    assert len(folds) == 9

    seen_tests: list[int] = []
    expected_val_subjects = [3, 3, 2, 2, 2, 2, 2, 2, 2]
    for idx, fold in enumerate(folds):
        assert fold.fold == idx
        assert fold.test_subjects == (idx + 1,)
        assert fold.val_subjects == (expected_val_subjects[idx],)
        assert len(fold.train_subjects) == 7
        assert len(fold.val_subjects) == 1
        assert len(fold.test_subjects) == 1

        train_set = set(fold.train_subjects)
        val_set = set(fold.val_subjects)
        test_set = set(fold.test_subjects)
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert train_set | val_set | test_set == set(BNCI2014_001_SUBJECTS)
        seen_tests.append(fold.test_subjects[0])

    assert seen_tests == list(BNCI2014_001_SUBJECTS)


@pytest.mark.parametrize(
    "bad_subjects",
    [
        [1, 2],
        [1, 1, 2, 3],
    ],
)
def test_build_loso_folds_rejects_invalid_subjects(bad_subjects: list[int]) -> None:
    """Reject too-small or duplicate subject lists."""
    with pytest.raises(ValueError):
        build_loso_folds(bad_subjects)


@pytest.mark.parametrize("n_classes", [2, 3, 4, 5, 10])
def test_chance_normalized_balanced_accuracy_equation_4(n_classes: int) -> None:
    """Verify Eq. 4 maps 1/K -> 0.5, 1.0 -> 1.0, and midpoint -> 0.75."""
    chance = 1.0 / n_classes
    assert chance_normalized_balanced_accuracy(chance, n_classes) == pytest.approx(0.5)
    assert chance_normalized_balanced_accuracy(1.0, n_classes) == pytest.approx(1.0)
    midpoint = 0.5 * (1.0 + chance)
    assert chance_normalized_balanced_accuracy(midpoint, n_classes) == pytest.approx(
        0.75
    )


def test_chance_normalized_balanced_accuracy_binary_and_4class_values() -> None:
    """Verify K=2 identity and K=4 closed-form values plus invalid K guard."""
    assert chance_normalized_balanced_accuracy(0.63, n_classes=2) == pytest.approx(0.63)
    assert chance_normalized_balanced_accuracy(0.50, n_classes=4) == pytest.approx(
        2.0 / 3.0
    )
    assert chance_normalized_balanced_accuracy(0.0, n_classes=4) == pytest.approx(
        1.0 / 3.0
    )
    with pytest.raises(ValueError):
        chance_normalized_balanced_accuracy(0.5, n_classes=1)


def _make_synthetic_subject_features(
    n_subjects: int = 9,
    trials_per_class: int = 12,
    n_classes: int = 4,
    n_signal_dims: int = 4,
    n_noise_dims: int = 40,
    signal_scale: float = 2.0,
    seed: int = 123,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Create a deterministic 4-class multi-subject dataset for probe unit tests."""
    rng = np.random.default_rng(seed)
    class_means = np.eye(n_classes, n_signal_dims, dtype=np.float32) * signal_scale
    features: dict[int, np.ndarray] = {}
    labels: dict[int, np.ndarray] = {}
    for subj in range(1, n_subjects + 1):
        xs = []
        ys = []
        for cls in range(n_classes):
            sig = rng.normal(
                loc=class_means[cls], scale=0.8, size=(trials_per_class, n_signal_dims)
            )
            noise = rng.normal(
                loc=0.0, scale=2.5, size=(trials_per_class, n_noise_dims)
            )
            xs.append(np.concatenate([sig, noise], axis=1).astype(np.float32))
            ys.append(np.full(trials_per_class, cls, dtype=np.int64))
        features[subj] = np.concatenate(xs, axis=0)
        labels[subj] = np.concatenate(ys, axis=0)
    return features, labels


def test_c_selection_via_val_kappa_vs_fixed_c_1() -> None:
    """Verify tuned C selects by validation kappa and fixed C=1 stays fixed."""
    features, labels = _make_synthetic_subject_features()
    folds = build_loso_folds(BNCI2014_001_SUBJECTS)

    (tuned_metrics, tuned_preds, tuned_probas), (fixed_metrics, fixed_preds, _) = (
        run_loso_tuned_and_fixed(
            "synth",
            features,
            labels,
            folds,
            c_values=DEFAULT_C_GRID,
            fixed_c=FIXED_C_VALUE,
            verbose=False,
        )
    )

    assert len(tuned_metrics) == 9
    assert len(fixed_metrics) == 9
    for m_tuned, m_fixed in zip(tuned_metrics, fixed_metrics):
        assert m_tuned.selected_c in DEFAULT_C_GRID
        assert m_fixed.selected_c == pytest.approx(1.0)
        assert m_tuned.val_cohen_kappa >= m_fixed.val_cohen_kappa - 1e-12
        assert m_tuned.test_chance_norm_bacc == pytest.approx(
            chance_normalized_balanced_accuracy(m_tuned.test_balanced_accuracy, 4)
        )
        assert tuned_preds[m_tuned.fold].shape == (48,)
        assert tuned_probas[m_tuned.fold].shape == (48, 4)
        assert fixed_preds[m_fixed.fold].shape == (48,)

    summary = summarize_loso_folds(tuned_metrics)
    raw_baccs = np.array([m.test_balanced_accuracy for m in tuned_metrics])
    assert summary["n_folds"] == 9
    assert summary["total_test_trials"] == 9 * 48
    assert summary["mean_balanced_accuracy"] == pytest.approx(float(raw_baccs.mean()))
    assert summary["sd_balanced_accuracy"] == pytest.approx(
        float(raw_baccs.std(ddof=0))
    )

    # Also verify fixed_c outside c_values and empty c_values validation.
    fold0 = folds[0]
    tr_x = np.concatenate([features[s] for s in fold0.train_subjects], axis=0)
    tr_y = np.concatenate([labels[s] for s in fold0.train_subjects], axis=0)
    va_x = features[fold0.val_subjects[0]]
    va_y = labels[fold0.val_subjects[0]]
    te_x = features[fold0.test_subjects[0]]
    te_y = labels[fold0.test_subjects[0]]
    (tm_sub, _, _), (fm_sub, _, _) = fit_fold_tuned_and_fixed(
        tr_x, tr_y, va_x, va_y, te_x, te_y, fold0, c_values=(0.01, 0.1), fixed_c=1.0
    )
    assert tm_sub.selected_c in (0.01, 0.1)
    assert fm_sub.selected_c == pytest.approx(1.0)

    with pytest.raises(ValueError, match="non-empty"):
        fit_fold_tuned_and_fixed(tr_x, tr_y, va_x, va_y, te_x, te_y, fold0, c_values=())


def test_fit_linear_probe_strict_tie_break_keeps_smallest_c() -> None:
    """On perfectly separable data with identical val kappa=1, first C wins."""
    folds = build_loso_folds([1, 2, 3])
    rng = np.random.default_rng(7)
    train_y = np.repeat(np.arange(4), 10)
    val_y = np.repeat(np.arange(4), 5)
    test_y = np.repeat(np.arange(4), 5)
    eye = np.eye(4, dtype=np.float32) * 20.0
    train_x = eye[train_y] + rng.normal(0, 0.01, size=(len(train_y), 4)).astype(
        np.float32
    )
    val_x = eye[val_y] + rng.normal(0, 0.01, size=(len(val_y), 4)).astype(np.float32)
    test_x = eye[test_y] + rng.normal(0, 0.01, size=(len(test_y), 4)).astype(np.float32)

    (metrics, pred, _), (fixed_metrics, fixed_pred, _) = fit_fold_tuned_and_fixed(
        train_x,
        train_y,
        val_x,
        val_y,
        test_x,
        test_y,
        folds[0],
        c_values=DEFAULT_C_GRID,
        fixed_c=FIXED_C_VALUE,
    )
    assert metrics.val_cohen_kappa == pytest.approx(1.0)
    assert metrics.selected_c == pytest.approx(DEFAULT_C_GRID[0])
    assert np.array_equal(pred, test_y)
    assert fixed_metrics.selected_c == pytest.approx(FIXED_C_VALUE)
    assert np.array_equal(fixed_pred, test_y)


def test_compare_paired_predictions_and_tensor_parity() -> None:
    """Verify paired prediction diff breakdown and tensor parity calculations."""
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    pred_a = np.array([0, 1, 2, 3, 0, 0, 2, 2])  # 6/8 correct (bacc=0.75)
    pred_b = np.array([0, 1, 2, 0, 0, 1, 2, 2])  # 6/8 correct (bacc=0.75), 2 diffs
    proba_a = np.eye(4)[pred_a] * 0.7 + 0.075
    proba_b = np.eye(4)[pred_b] * 0.7 + 0.075

    same = compare_paired_predictions(
        0,
        1,
        y_true,
        pred_a,
        pred_a,
        selected_c_a=0.1,
        selected_c_b=0.1,
        proba_a=proba_a,
        proba_b=proba_a,
    )
    assert same.agreement_rate == pytest.approx(1.0)
    assert same.n_differ == 0
    assert same.delta_bacc_b_minus_a == pytest.approx(0.0)
    assert same.max_proba_abs_diff == pytest.approx(0.0)

    diff = compare_paired_predictions(
        0,
        1,
        y_true,
        pred_a,
        pred_b,
        selected_c_a=0.1,
        selected_c_b=1.0,
        proba_a=proba_a,
        proba_b=proba_b,
    )
    assert diff.n_trials == 8
    assert diff.n_agree == 6
    assert diff.n_differ == 2
    assert diff.agreement_rate == pytest.approx(0.75)
    assert diff.both_correct == 5
    assert diff.a_only_correct == 1
    assert diff.b_only_correct == 1
    assert diff.both_wrong == 1
    assert diff.delta_bacc_b_minus_a == pytest.approx(0.0)
    assert diff.max_proba_abs_diff == pytest.approx(0.7)

    with pytest.raises(ValueError):
        compare_paired_predictions(
            0, 1, y_true, pred_a[:-1], pred_b, selected_c_a=1.0, selected_c_b=1.0
        )

    trials_a = {1: np.ones((4, 2, 10), dtype=np.float32) * np.arange(10)}
    trials_b = {1: trials_a[1] + 0.25}
    labs = {1: np.array([0, 1, 2, 3], dtype=np.int64)}
    parity = compute_tensor_parity(trials_a, labs, trials_b, labs)
    assert parity["all_labels_exact_match"] is True
    assert parity["overall_max_abs_diff_uv"] == pytest.approx(0.25)
    assert parity["min_subject_pearson_r"] == pytest.approx(1.0)


def test_eegpt_channel_vocab_and_token_flattening_shape() -> None:
    """Verify all 22 BCI IV-2a channels match EEGPT vocab and flatten shape."""
    for ch in BNCI2014_001_CHANNELS:
        assert ch.upper() in EEGPT_CHANNEL_DICT

    tiny_model = EEGPTTransformer(
        embed_dim=16, embed_num=4, depth=1, num_heads=2, mlp_ratio=2.0
    ).eval()
    trials = {1: np.zeros((3, len(BNCI2014_001_CHANNELS), 768), dtype=np.float32)}
    embs, stats = extract_eegpt_token_flattened_embeddings(
        trials, BNCI2014_001_CHANNELS, tiny_model, device="cpu", batch_size=2
    )
    # 768 / 64 = 12 patches * 4 summary tokens * 16 dim = 768 features
    assert embs[1].shape == (3, 12 * 4 * 16)
    assert stats["embedding_dim"] == 12 * 4 * 16

    with pytest.raises(ValueError, match="patch size"):
        extract_eegpt_token_flattened_embeddings(
            {1: np.zeros((2, 22, 700), dtype=np.float32)},
            BNCI2014_001_CHANNELS,
            tiny_model,
            device="cpu",
        )

    extracted = extract_target_encoder_state(
        {"state_dict": {"target_encoder.w": torch.zeros(1), "other.w": torch.ones(1)}}
    )
    assert list(extracted.keys()) == ["w"]
    with pytest.raises(KeyError):
        extract_target_encoder_state({"other.w": torch.ones(1)})


def test_parse_args_portable_defaults_and_extract_stage_validation() -> None:
    """Verify CLI defaults have no hardcoded paths and --stage extract checks cache."""
    args = parse_args([])
    assert args.cache_dir is None
    assert args.mne_data is None
    assert args.stage == "all"
    assert args.embeddings_cache is None

    with pytest.raises(ValueError, match="--stage extract requires --embeddings-cache"):
        main(["--stage", "extract"])


def test_legacy_standard_montage_compat_restores_on_exception() -> None:
    """Verify MNE 1.14 montage shim maps legacy aliases and restores on error."""
    orig_mne = mne.channels.make_standard_montage
    orig_bnci = (
        moabb_bnci_base.make_standard_montage if moabb_bnci_base is not None else None
    )

    with pytest.raises(RuntimeError, match="boom"):
        with _LegacyStandardMontageCompat():
            montage = mne.channels.make_standard_montage("standard_1005")
            assert montage is not None
            raise RuntimeError("boom")

    assert mne.channels.make_standard_montage is orig_mne
    if moabb_bnci_base is not None:
        assert moabb_bnci_base.make_standard_montage is orig_bnci
